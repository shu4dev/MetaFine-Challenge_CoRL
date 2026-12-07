#!/bin/bash
# DH-T1 chain (rules: research/work/dh_t1/PLAN.md). Reruns skip finished steps; after a reboot just start it again.
#  SMOKE=1: 20-step training into outputs/t1_dh_smoke, then stop.
#  1. train DH-T1 (D-T1's run + hinge), 2. merge, 3. dev check || test2 s0, then test2 s1 || s2, 4. compare.py tables
cd /home/dongheon/workspace/cs593/MetaFine-Challenge_CoRL || exit 1
source ~/anaconda3/etc/profile.d/conda.sh && conda activate cs593
export HF_HUB_OFFLINE=1 PYTHONPATH=.
W=research/work/dh_t1
L=$W/run.log
P=outputs/t1_p/checkpoints/010000
PR=$W/priors/t1_dh_hinge_stage.npz
BC=demos/CoRL/grasp_part/mixed/lerobot
A=research/work/t1/aim
S=$A/test2_seeds.json
STEPS=2000 D=outputs/t1_dh SF=500
[ "${SMOKE:-0}" = 1 ] && { STEPS=20 D=outputs/t1_dh_smoke SF=20; }
say() { echo "== $(date '+%F %T') $*" >> $L; }
ev() {  # name model-dir seeds-file torch-seed
  awk -F'\t' -v n="$1" '$1 == n {f = 1} END {exit !f}' $W/runs.tsv 2>/dev/null && return 0
  say "eval $1"
  python tools/run_eval.py --task grasp_part --policy-path $2/merged_model --seeds $3 --mode understanding \
    --torch-seed $4 --n-action-steps 25 --note "dh_t1 $1" > "$W/ev_$1.log" 2>&1
  d=$(tr -d '\000' < "$W/ev_$1.log" | grep "episodes ->" | tail -1 | sed -E 's#.*-> (.*)/episodes.csv#\1#'); d=${d#$PWD/}
  if [ -n "$d" ] && [ -f "$d/episodes.csv" ]; then printf "%s\t%s\n" "$1" "$d" >> $W/runs.tsv; say "eval $1 done ($d)"
  else say "eval $1 FAILED"; fi
}
C=$D/checkpoints/$(printf %06d $STEPS)
if [ ! -f $C/pretrained_model/adapter_model.safetensors ]; then
  rm -rf $D $W/dh.csv* $W/dh.prior.csv
  say "train $D ($STEPS steps, prior $PR sha256 $(sha256sum $PR | cut -c1-16), lambda 0.2)"
  T3_PREF=research/work/t1/cf/pairs.json PREF_CF_ROOT=research/work/t1/cf PREF_BRANCH=1 PREF_SUM=1 PREF_DOSE=1 \
  PREF_DOSE_BC=1 PREF_HELD_AT=1000,2000 PREF_GATE_AT=1000 PREF_XFER_AT=0 PREF_BRANCH_SEED=2000 \
  PREF_AIM=$A/pairs.json PREF_AIM_BC=1 PREF_LOG=$W/dh.csv \
  PRIOR_PATH=$PR PRIOR_DATASET_ROOT=$BC PRIOR_LAMBDA=0.2 PRIOR_TMAX=1 PRIOR_LOG=$W/dh.prior.csv \
  python final_study/train_cfpo_hinge.py \
    --policy.path=$P/merged_model --dataset.repo_id=grasp_part_mixed \
    --dataset.root=$BC --dataset.video_backend=pyav \
    --output_dir=$D --job_name=t1_dh --steps=$STEPS --batch_size=4 --num_workers=8 --seed=2000 \
    --save_freq=$SF --log_freq=100 --policy.push_to_hub=false --policy.device=cuda \
    --policy.gradient_checkpointing=true --policy.dtype=bfloat16 --policy.train_expert_only=false \
    --policy.optimizer_lr=1e-4 --policy.scheduler_decay_lr=1e-5 \
    --peft.method_type=LORA --peft.r=16 --peft.target_modules=all-linear \
    '--rename_map={"observation.images.base_camera":"observation.images.base_0_rgb","observation.images.hand_camera":"observation.images.left_wrist_0_rgb"}' \
    > $W/train$([ "${SMOKE:-0}" = 1 ] && echo _smoke).log 2>&1 || { say "training FAILED"; exit 1; }
  say "trained"
fi
[ "${SMOKE:-0}" = 1 ] && { say "SMOKE done: $(tr -d '\n ' < $D/cfpo_hinge.json | grep -o '"forward_calls".*')"; exit 0; }
[ -f $C/merged_model/config.json ] || CUDA_VISIBLE_DEVICES= python tools/merge_lora.py $C/pretrained_model $C/merged_model >> $L 2>&1
[ -f $C/merged_model/config.json ] || { say "merge FAILED"; exit 1; }
say "merged"
ev t1_dh@dev $C research/work/t1/dev_seeds.json 0 &
ev t1_dh@test2 $C $S 0 &
wait
ev t1_dh@test2@s1 $C $S 1 &
ev t1_dh@test2@s2 $C $S 2 &
wait
g() { grep -E "^$1@test2(@s[12])?	" $2 | cut -f2 | paste -sd, ; }
for tol in 0.05 0; do
  python final_study/compare.py --ref d_t1 --model b0_t1=$(g t1_b0 $A/runs.tsv) --model p_t1=$(g t1_p $A/runs.tsv) \
    --model d_t1=$(g t1_aimD $A/runs.tsv) --model dh_t1=$(g t1_dh $W/runs.tsv) --time-tol $tol \
    --out $W/reports/test2_tol$tol >> $L 2>&1 || say "compare tol $tol FAILED"
done
say "DONE"
