import torch
import numpy as np
import torch.nn.functional as F
import re

from DLM_generate.data_loader import LOADER_FN, PROCESS_FN
import argparse
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import gc
import json
'''
triviaqa_train.pt  → [2000, 128, 128]
triviaqa_val.pt    → [200, 128, 128]
triviaqa_test.pt   → [200, 128, 128]

'''



def pars_args():
    parser = argparse.ArgumentParser(description="A scrip for evaluating hallucination for LLada-8B")
    parser.add_argument('--model', default='Instruct', choices=['Instruct','Base'])
    parser.add_argument("--temperature", type=float, default=0., help="Sampling temperature for generation")
    parser.add_argument("--remasking", type=str, default="low_confidence", choices=["low_confidence", "random"], help="Remasking strategy")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--gen_length", type=int, default=128)
    parser.add_argument("--block_length", type=int, default=128)
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--cfg_scale', type=float, default=1.0, help="Classifier-free guidance scale")
    parser.add_argument('--device', type=int, default=0, help="GPU ID to use")
    parser.add_argument("--task", type=str, default = "train")
    parser.add_argument("--generate_task", type=str, default="emb", help="Generation task")
    parser.add_argument("--num_examples", type=int, default=None, help="Limit number of examples (for quick testing)")
    # parser.add_argument("--output_index", type=int, default=128, help="Index of the output to return during generation")


    args = parser.parse_args()
    return args



def add_gumbel_noise(logits, temperature):
    '''
    The Gumbel max is a method for sampling categorical distributions.
    According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
    Thus, we use float64.
    '''
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise # This is not the exact gumble noise formula


def get_num_transfer_tokens(mask_index, steps):
    '''
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned at each step should be consistent.

    This function is designed to precompute the number of tokens that need to be transitioned at each step
    this numbers are almost equally sliced.
    '''
    mask_num = mask_index.sum(dim=1, keepdim=True)

    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens


@ torch.no_grad()
def generate(model, tokenizer, prompt, result_dict, gen_length=128, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336):
    """
    Same generation procedure as the original generate_interoutput.py, except
    the returned per-step signal is a 7-component risk score instead of raw
    entropy.

    Risk components for each generated token at each diffusion step:
      1. 1 - confidence
      2. normalized entropy
      3. 1 - probability of the final target token
      4. token flip
      5. remasking / reconsideration
      6. late jump in target-token probability
      7. top mismatch with final target token

    A deterministic first pass obtains the final generated target tokens.
    A second pass repeats the same trajectory and records the risk score.
    """
    block_length = gen_length
    steps = gen_length

    def run_generation(target_tokens=None, record_risk=False):
        x = torch.full(
            (1, prompt.shape[1] + gen_length),
            mask_id,
            dtype=torch.long
        ).to(model.device)
        x[:, :prompt.shape[1]] = prompt.clone()

        prompt_index = (x != mask_id)

        assert gen_length % block_length == 0
        num_blocks = gen_length // block_length

        assert steps % num_blocks == 0
        steps_per_block = steps // num_blocks

        outputlist = []
        outputrisk = []

        # History used by temporal risk components.
        prev_argmax = None
        ever_unmasked = torch.zeros_like(x, dtype=torch.bool)
        target_prob_history = []

        for num_block in range(num_blocks):
            block_mask_index = (
                x[:, prompt.shape[1] + num_block * block_length:
                    prompt.shape[1] + (num_block + 1) * block_length] == mask_id
            )
            num_transfer_tokens = get_num_transfer_tokens(
                block_mask_index, steps_per_block
            )

            for i in range(steps_per_block):
                mask_index = (x == mask_id)

                if cfg_scale > 0.:
                    un_x = x.clone()
                    un_x[prompt_index] = mask_id
                    x_ = torch.cat([x, un_x], dim=0)
                    logits = model(x_).logits
                    logits, un_logits = torch.chunk(logits, 2, dim=0)
                    logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
                else:
                    logits = model(x).logits

                logits_with_noise = add_gumbel_noise(
                    logits, temperature=temperature
                )
                x0 = torch.argmax(logits_with_noise, dim=-1)

                if record_risk:
                    intermediate_answer = tokenizer.batch_decode(
                        x0[:, prompt.shape[1]:],
                        skip_special_tokens=True
                    )[0]
                    result_dict['step_output'].append(intermediate_answer)

                    # Compute in float32 for stable probabilities/entropy.
                    probs = F.softmax(logits.float(), dim=-1)
                    pred_tokens = torch.argmax(logits, dim=-1)

                    # 1) Uncertainty = 1 - max softmax confidence
                    confidence = probs.max(dim=-1).values
                    uncertainty = 1.0 - confidence

                    # 2) Entropy normalized by log(vocabulary size)
                    log_probs = torch.log(probs.clamp_min(1e-9))
                    entropy = -(probs * log_probs).sum(dim=-1)
                    normalized_entropy = entropy / np.log(probs.shape[-1])
                    normalized_entropy = normalized_entropy.clamp(0.0, 1.0)

                    # Final target tokens occupy only the generated region.
                    full_target = x.clone()
                    full_target[:, prompt.shape[1]:] = target_tokens

                    # 3) 1 - probability assigned to final target token
                    target_prob = torch.gather(
                        probs,
                        dim=-1,
                        index=full_target.unsqueeze(-1)
                    ).squeeze(-1)
                    one_minus_target_prob = 1.0 - target_prob

                    # 4) Did current argmax change from previous recorded step?
                    if prev_argmax is None:
                        token_flip = torch.zeros_like(confidence)
                    else:
                        token_flip = (pred_tokens != prev_argmax).float()

                    # 5) Was a previously unmasked position masked again?
                    remasked = (ever_unmasked & mask_index).float()

                    # 6) Positive jump over mean target probability of last 3 steps
                    if len(target_prob_history) == 0:
                        late_jump = torch.zeros_like(target_prob)
                    else:
                        recent = target_prob_history[-3:]
                        recent_mean = torch.stack(recent, dim=0).mean(dim=0)
                        late_jump = (target_prob - recent_mean).clamp(0.0, 1.0)

                    # 7) Current top prediction differs from final target token
                    top_mismatch = (pred_tokens != full_target).float()

                    risk = (
                        uncertainty
                        + normalized_entropy
                        + one_minus_target_prob
                        + token_flip
                        + remasked
                        + late_jump
                        + top_mismatch
                    ) / 7.0
                    risk = risk.clamp(0.0, 1.0)

                    outputrisk.append(risk[:, prompt.shape[1]:])

                    prev_argmax = pred_tokens.clone()
                    target_prob_history.append(target_prob.clone())

                if remasking == 'low_confidence':
                    p = F.softmax(logits, dim=-1)
                    x0_p = torch.squeeze(
                        torch.gather(
                            p,
                            dim=-1,
                            index=torch.unsqueeze(x0, -1)
                        ),
                        -1
                    )
                elif remasking == 'random':
                    x0_p = torch.rand(
                        (x0.shape[0], x0.shape[1]),
                        device=x0.device
                    )
                else:
                    raise NotImplementedError(remasking)

                x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf

                x0 = torch.where(mask_index, x0, x)
                outputlist.append(x0[:, prompt.shape[1]:])

                confidence_for_transfer = torch.where(
                    mask_index, x0_p, -np.inf
                )

                transfer_index = torch.zeros_like(
                    x0, dtype=torch.bool, device=x0.device
                )
                for j in range(confidence_for_transfer.shape[0]):
                    _, select_index = torch.topk(
                        confidence_for_transfer[j],
                        k=num_transfer_tokens[j, i]
                    )
                    transfer_index[j, select_index] = True

                x[transfer_index] = x0[transfer_index]

                # Track positions that have ever become unmasked.
                ever_unmasked |= (x != mask_id)

        final_output = torch.cat(outputlist, dim=0)

        if record_risk:
            outputrisk = torch.cat(outputrisk, dim=0)
            return x, final_output, outputrisk

        return x, final_output, None

    # Pass 1: obtain deterministic final generated tokens.
    first_x, _, _ = run_generation(record_risk=False)
    target_tokens = first_x[:, prompt.shape[1]:].clone()

    # Pass 2: same generation, now compute risk against final target tokens.
    return run_generation(
        target_tokens=target_tokens,
        record_risk=True
    )

def extract_answer(text):
    match = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    else:
        return text
    

def main():
    print(">>> risk.py started")
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    gc.collect()

    args = pars_args()
    device = f"cuda:{args.device}"
    Path = "/home/ee/phd/eez248435/TraceDet-/model_cache"
    model = AutoModel.from_pretrained(f'GSAI-ML/LLaDA-8B-{args.model}', trust_remote_code=True,
                                               torch_dtype=torch.bfloat16, cache_dir=f'{Path}/llada_model_{args.model}').to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(f'GSAI-ML/LLaDA-8B-{args.model}', trust_remote_code=True, cache_dir=f'{Path}/llada_model_{args.model}')

    remasking = args.remasking
    gen_length = args.gen_length
    steps = args.steps
    cfg_scale = args.cfg_scale
    dataset_name = args.dataset
    task = args.task
    model_name = args.model

    data = LOADER_FN[dataset_name](task)
    ##############33
    if args.num_examples is not None:
        data = data[:args.num_examples]
    #############
    result_list = []
    emb_list = []
    risk_list = []


    for example in tqdm(data):
        if 'Question' in example:
            question = example['Question']
        elif 'question' in example:
            question = example['question']
        else:
            raise KeyError("Missing 'question' field in example")
        label, prompt = PROCESS_FN[dataset_name](example)
        result = {
                "question": question,
                "label": label,
                "answer": None,
                "is_hallucination": "Unknown",
                "step_output":[]
            }
        input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(model.device)

        raw_answer, step_list, step_risk_scores = generate(model, tokenizer, input_ids, result, temperature=args.temperature, remasking=remasking, gen_length=gen_length, cfg_scale=cfg_scale)
        result['answer'] = extract_answer(tokenizer.batch_decode(raw_answer[:, input_ids.shape[1]:], skip_special_tokens=True)[0])
        emb_list.append(step_list.unsqueeze(0))
        risk_list.append(step_risk_scores.unsqueeze(0))

        result_list.append(result)
    emb_list = torch.cat(emb_list, dim=0)
    risk_list = torch.cat(risk_list, dim=0)
    if args.generate_task == "risk":
        torch.save(risk_list, f"./DLM_generate/process_data/{dataset_name}_{model_name}_{args.gen_length}_risk/{dataset_name}_{task}.pt")
    else:
        torch.save(emb_list, f"./DLM_generate/process_data/{dataset_name}_{model_name}_{args.gen_length}_emb/{dataset_name}_{task}.pt")

    with open(f"./DLM_generate/process_data/{dataset_name}_{model_name}_{args.gen_length}_{args.generate_task}/{dataset_name}_{task}_resultlist.json", "w", encoding="utf-8") as f:
        json.dump(result_list, f, indent=2, ensure_ascii=False)
        
        


if __name__ == '__main__': 
    main()

    





