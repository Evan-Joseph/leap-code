"""Offline LEAP: paired contrasts conditional on observed training seeds, not a seed CI."""
import argparse, csv, hashlib, tempfile, tarfile, sys
from pathlib import Path
import numpy as np
import build_paper_truth_artifacts as b
sys.path.insert(0, str(b.SCRIPTS))
import run_vlm_evaluation_vllm as vllm

D = b.ROOT / "docs"
src = b.EVAL / "neucom_revision_2026_cloud_archives"
def load(row, score):
    b.require(Path(row["run"]).name == row["run"], "invalid run tag")
    f, = src.glob("pod_*/" + row["run"] + "_artifacts.tar.gz")
    b.require(hashlib.sha256(f.read_bytes()).hexdigest() == row["sha256"], str(f))
    with tempfile.TemporaryDirectory() as tmp, tarfile.open(f) as tar:
        dirs = {c: Path(tmp)/"eval"/name for c, _, name, *_ in b.DIMS}
        for folder in dirs.values():
            folder.mkdir(parents=True)
            for name in ("output.json", "final_score.json"):
                (folder/name).write_bytes(tar.extractfile("./eval/"+folder.name+"/"+name).read())
        result, rec = b.evaluate(dirs, score, set(b.read(b.SEQ)), collect=True)
        by_id = {}
        for c, folder in dirs.items():
            keys = b.episodes(b.read(folder/"output.json"))
            rejected = {(x["task"],x["example"]) for x in result["dimensions"][c]["scorer_rejections"] if x["contract"]=="norm"}
            for (task, ep), (gt, gt_norm, pred, dep, raw, norm) in zip(keys, rec[c], strict=True):
                alt = 0.
                if pred is not None and vllm.scoreable_sequence(pred):
                    alt = score(gt, vllm.normalize_skill_sequence(pred), dep)["total_score"]
                skill = entity = 0.
                if pred is not None and (task,ep) not in rejected:
                    val = score(gt_norm, b.normalize_skill_sequence(pred), dep)
                    skill,entity=val["skill_match_score"],val["entity_match_score"]
                b.require(abs(0.4*(skill+entity)-norm)<1e-6, "unexpected scorer contract")
                by_id[c, task, ep] = (100.*(pred is not None), raw, norm, skill, entity, alt)
        ids = sorted(by_id)
        arr = np.array([by_id[k] for k in ids])
        b.require(len(ids)==4500 and result["fs_mismatches"]==0, str(f))
        return ids, arr[:, :5], arr[:, 5]

def run(final=False):
    dest = D / "LEAP_1228_final" if final else D
    manifest = "LEAP_20261228_recheck.csv"
    score = b.local_module(b.UTIL).get_final_score
    data, sensitivity = {}, []
    if final:
        with (D/manifest).open() as fp, (dest/manifest).open() as new:
            original, extended = list(csv.DictReader(fp)), list(csv.DictReader(new))
        last = "lora_r64_a128_attn_mlp_lr2e4_seed44_normal"
        b.require(len(original)==39 and extended[:-1]==original and extended[-1]["run"]==last,
                  "Expected unchanged 39-run snapshot plus r64 seed 44")
    with (dest/manifest).open() as fp:
        for row in csv.DictReader(fp):
            keys, arr, alt = load(row, score)
            if not data:
                ids = keys
                tasks = [k[:2] for k in ids[::100]]
                b.require(len(set(tasks))==45 and [k[:2] for k in ids]==[t for t in tasks for _ in range(100)], "task keys")
                strata = [np.where(np.array([t[0] for t in tasks])==c)[0] for c in b.DIM]
            b.require(keys==ids and row["run"] not in data, row["run"])
            obs = np.mean([arr.reshape(45,100,5)[i].mean((0,1)) for i in strata],0)
            b.require(np.allclose(obs[:3],[float(row[k]) for k in ("macro_parse_pct","macro_raw","macro_norm")],rtol=0,atol=1e-7),row["run"])
            data[row["run"]] = arr
            alt_mean = np.mean([alt.reshape(45,100)[i].mean() for i in strata])
            sensitivity.append([row["run"],obs[2],alt_mean,int((abs(alt-arr[:,2])>1e-6).sum())])
    b.require(len(data)==(40 if final else 39), "Unexpected run count")
    with (dest/"LEAP_norm_1228.csv").open("w") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["run","paper_norm","edge_norm","episodes_different"])
        w.writerows(sensitivity)
    def series(prefix):
        matches = sorted(k for k in data if k.startswith(prefix))
        target = [42,43,44] if prefix in ("full_sft_steps","full_sft_clean","lora_p0_r16") else None
        if prefix.startswith("lora_r64"):
            target = [42,43,44] if final else [42,43]
        if target:
            b.require([int(k.split("seed")[-1][:2]) for k in matches]==target,prefix)
        else:
            b.require(len(matches)==1,prefix)
        return np.stack([data[k] for k in matches])
    s,ctrl,r16,r64 = map(series, ["full_sft_steps","full_sft_clean","lora_p0_r16","lora_r64_a128_attn_mlp_lr2"])
    prose,shuffle,base,anchor = map(series, ["full_sft_unnumbered","full_sft_shuffled","l2_dec_base_mt512_rp100","l2_dec_sft5k_mt512_rp100"])
    pairs = [("SFT-Control",s,ctrl),("SFT-r16",s,r16),("r64-SFT_s42",r64[:1],s[:1]),("r64-SFT_s43",r64[1:2],s[1:2]),
             ("prose-steps_s42",prose,s[:1]),("steps-shuffle_s42",s[:1],shuffle),("SFTanchor-Base",anchor,base)]
    for tag in ["text_only","mask_objects"]:
        v,u = [series("l2_vis_"+m+"_"+tag) for m in ("sft5k","base")]
        pairs.extend([("SFT-"+tag,anchor,v),("Base-"+tag,base,u),("interaction_"+tag,anchor-base,v-u)])
    for suffix in ("int","int_or_str"):
        pairs.append(("SFT-Base_schema_"+suffix,*[data["l2_json_"+m+"_xgrammar_"+suffix][None] for m in ("sft5k","base")]))
    for model, ref in (("base",base), ("sft5k",anchor), ("lora_p0",r16[:1])):
        for setting in ("mt512_rp115","mt1024_rp100","mt1024_rp115","mt2048_rp115"):
            pairs.append((model+"_"+setting+"-default",series("l2_dec_"+model+"_"+setting),ref))
    if final:
        # s42 influenced configuration selection. Keep follow-ups separate.
        pairs.extend([("r64-SFT_s44",r64[2:],s[2:]),
                      ("r64-SFT_followup_s43_s44",r64[1:],s[1:]),
                      ("r64-SFT_descriptive_all",r64,s)])
    with (dest/"LEAP_tasks_1228.csv").open("w") as tf, (dest/"LEAP_paired_1228.csv").open("w") as fp:
        tw=csv.writer(tf,lineterminator="\n")
        tw.writerow(["contrast","dimension","task","parse_delta_pp","raw_delta","norm_delta","skill_norm_delta","entity_norm_delta"])
        w=csv.writer(fp,lineterminator="\n"); w.writerow(["contrast","matched_seeds","metric","delta","lo95","hi95","both_parse_contribution","one_parse_contribution"])
        for name,a,z in pairs:
            b.require(a.shape==z.shape, name)
            diff=a-z
            both=diff*((a[:,:,:1]>0)&(z[:,:,:1]>0))
            task=lambda x:x.mean(0).reshape(45,100,5).mean(1)
            for key, delta in zip(tasks,task(diff),strict=True):
                tw.writerow([name,*key,*delta])
            # Same stratified task sampling as audit_neucom_zero_gpu_revision.run_task_clustered_stats.
            rng=np.random.default_rng(20261228)
            boot=np.zeros((100000,5))
            for idx in strata:
                draws=rng.choice(idx,(len(boot),len(idx)))
                boot+=task(diff)[draws].mean(1)/6
            macro=lambda x: np.mean([task(x)[i].mean(0) for i in strata],0)
            for j,metric in enumerate(["parse_pp","raw","norm","skill_norm","entity_norm"]):
                split=[] if name.startswith("interaction") else [macro(both)[j],macro(diff-both)[j]]
                w.writerow([name,len(a),metric,*[round(v,5) for v in [macro(diff)[j],*np.percentile(boot[:,j],[2.5,97.5]),*split]],*(['',''] if not split else [])])
if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--final", action="store_true", help="Check 40 runs in docs/LEAP_1228_final, leave 39-run CSVs intact")
    run(cli.parse_args().final)
