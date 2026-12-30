import json, re, statistics

preds = [json.loads(l) for l in open("/workspace/abc130k/preds_checkpoint-300.jsonl") if l.strip()]
vals  = [json.loads(l) for l in open("/workspace/abc130k/datasets/val.jsonl") if l.strip()]

n = min(len(preds), len(vals))
valid_json, unclosed_trunc, syntax_err, rep_loop = 0, 0, 0, 0
pred_lens, gt_lens = [], []

for i in range(n):
    resp = preds[i].get("response", "").strip()
    sol = vals[i]["solution"]
    gt_str = json.dumps(sol) if isinstance(sol, (dict, list)) else str(sol)
    pred_lens.append(len(resp))
    gt_lens.append(len(gt_str))

    # 检查是否存在同句连续复读 >= 3 次
    datas = re.findall(r'"data"\s*:\s*"([^"]+)"', resp)
    has_rep = any(datas[j] == datas[j+1] == datas[j+2] for j in range(len(datas) - 2))
    if has_rep:
        rep_loop += 1

    try:
        json.loads(resp)
        valid_json += 1
    except Exception:
        if not resp.endswith("}"):
            unclosed_trunc += 1
        else:
            syntax_err += 1

print(f"总样本: {n}")
print(f"  合法闭合 JSON : {valid_json} ({valid_json/n:.1%})")
print(f"  未闭合截断    : {unclosed_trunc} ({unclosed_trunc/n:.1%})")
print(f"  闭合但语法错  : {syntax_err} ({syntax_err/n:.1%})")
print(f"  出现3连复读   : {rep_loop} ({rep_loop/n:.1%})")
print(f"PRED 字符数 -> P50={int(statistics.median(pred_lens))}, Max={max(pred_lens)}")
print(f"GT   字符数 -> P50={int(statistics.median(gt_lens))}, Max={max(gt_lens)}")
