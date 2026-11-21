"""Check every `path:line` citation in CODE_WALKTHROUGH.md against the cited source line(s).
Read-only. Run from anywhere:  experiments/l1/.venv/bin/python scripts/verify_code_walkthrough.py
Exits 1 if any citation does not contain its expected symbol/statement or has no expectation entry."""
import os, re, sys
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))+"/"
md=open(ROOT+"CODE_WALKTHROUGH.md",encoding="utf-8").read()
cites=sorted(set(re.findall(r"`((?:experiments|tests)/[\w/\.]+\.py):(\d+(?:-\d+)?)`",md)))
# expected: (path, first line) -> substring that must appear within the cited range (+1 line slack)
EXP={
("experiments/l1_audit/audit.py","75-84"):["random.Random(0)","others"],
("experiments/l1_audit/audit.py","117"):["all(x[","any(x["],
("experiments/pilot/core.py","100"):["def swap_flags"],
("experiments/pilot/core.py","288"):["def train_step"],
("experiments/pilot/core.py","145"):["USES_SWAP"],
("experiments/tier_a/tier_a.py","167"):["def swap_audit"],
("experiments/tier_a/tier_a.py","82"):["def atom_tables"],
("experiments/tier_a/tier_a.py","47-49"):["Q_SWAP","N_SWAPS","Q_FLAG_CORRECT"],
("experiments/pilot/core.py","122"):["def adv_neutral"],
("experiments/tier_a/tier_a.py","145"):["def group_advantages"],
("experiments/tier_a/tier_a_loo.py","51"):["def group_advantages"],
("experiments/pilot/core.py","128"):["if m <= 1"],
("experiments/pilot/core.py","135"):["def adv_penalise_loo"],
("experiments/pilot/core.py","117"):["def adv_drgrpo_loo"],
("experiments/tier_a/tier_a.py","152"):['"Penalise"'],
("experiments/tier_a/tier_a_loo.py","59"):['"Penalise-LOO"'],
("experiments/pilot/core.py","144"):["REWARD"],
("experiments/pilot/core.py","142"):["ADV"],
("experiments/pilot/core.py","86"):["def v0"],("experiments/pilot/core.py","91"):["def s1"],
("experiments/pilot/core.py","35"):["OPENER"],
("experiments/l1_audit/audit.py","18"):["NUM"],("experiments/l1_audit/audit.py","29"):["def ans"],
("experiments/l1_audit/audit.py","22"):["def norm"],("experiments/l1_audit/audit.py","34"):["def clean"],
("experiments/l1_audit/audit.py","42"):["GOLD"],("experiments/pilot/core.py","45-61"):["NUM","def norm","def ans","def clean"],
("experiments/l1_audit/audit.py","56"):["def V0"],("experiments/l1_audit/audit.py","57"):["def S1"],
("experiments/l1_audit/audit.py","58-62"):["def S3"],("experiments/l1_audit/audit.py","63"):["def IV"],
("experiments/l1_audit/audit.py","43-47"):["IVSET","ANNOT"],("experiments/l1_audit/audit.py","19"):["ANNOT"],
("experiments/tier_a/tier_a.py","44"):["P, A, G"],("experiments/tier_a/tier_a.py","60"):["def policy"],
("experiments/tier_a/pilot_robust_grpo.py","113"):["def make_problems"],("experiments/tier_a/tier_a.py","50"):["BETA0"],
("experiments/tier_a/tier_a.py","105"):["def expected_advantages"],("experiments/tier_a/tier_a.py","133"):["def expected_step"],
("experiments/tier_a/tier_a.py","315"):["def sanity"],("experiments/tier_a/tier_a.py","176"):["def sampled_step"],
("experiments/tier_a/tier_a.py","197"):["def run"],("experiments/tier_a/tier_a.py","215"):["def first_reach"],
("experiments/tier_a/tier_a.py","51"):["ACC_TARGET"],("experiments/tier_a/tier_a.py","227"):["def cell"],
("experiments/tier_a/tier_a.py","268"):["def u1_rule"],("experiments/tier_a/tier_a.py","55"):["MARGIN"],
("experiments/tier_a/tier_a.py","277"):["def u1_per_seed"],("experiments/tier_a/tier_a.py","291"):["def u2_rule"],
("experiments/tier_a/tier_a_loo.py","150"):["def u2_rule"],
("experiments/tier_a/tier_a_i4_u5.py","61"):["def i4_mc"],("experiments/tier_a/tier_a_i4_u5.py","90"):["def run_i4"],
("experiments/tier_a/tier_a_i4_u5.py","4-13"):["I4","PASS"],("experiments/tier_a/tier_a_i4_u5.py","111"):["leak_f_pooled"],
("experiments/tier_a/tier_a_i4_u5.py","110"):["leak_f ="],
("experiments/tier_a/tier_a_i4_u5.py","130"):["def u5_env"],("experiments/tier_a/tier_a_i4_u5.py","183"):["def train_u5"],
("experiments/tier_a/tier_a_i4_u5.py","200"):["def law_ratio"],("experiments/tier_a/tier_a_i4_u5.py","213"):["def run_u5"],
("experiments/tier_a/tier_a_i4_u5.py","15-27"):["U5"],("experiments/tier_a/tier_a_i4_u5.py","83"):["f_i ="],
("experiments/tier_a/tier_a_u5b.py","31"):["def train"],("experiments/tier_a/tier_a_u5b.py","50"):["def main"],
("experiments/tier_a/tier_a_u5b.py","8-14"):["R1","R3"],("experiments/tier_a/tier_a_u5b.py","77-79"):["R1","R3"],
("experiments/pilot/core.py","42"):["mps"],("experiments/pilot/core.py","164"):["float32"],
("experiments/pilot/core.py","27-42"):["MODEL","LORA","DEVICE"],("experiments/pilot/core.py","163"):["def build_model"],
("experiments/pilot/core.py","299"):["s1("],("experiments/pilot/core.py","300"):["v0("],("experiments/pilot/core.py","302"):["swap_flags"],
("experiments/pilot/core.py","311"):["ADV[method]"],("experiments/pilot/core.py","238"):["def backward_one"],
("experiments/pilot/core.py","321"):["backward_one"],("experiments/pilot/core.py","359"):["torch.optim.Adam"],
("experiments/pilot/core.py","293"):["SAMPLE_BASE + step"],("experiments/pilot/pilot.py","175"):["def train"],
("experiments/pilot/pilot.py","27"):["MAX_STEPS"],("experiments/pilot/core.py","39"):["CHUNK"],
("experiments/pilot/pilot.py","220-223"):["min(methods","CHUNK"],("experiments/pilot/pilot.py","203"):["s % 10"],
("experiments/pilot/core.py","259"):["def opener_logodds"],("experiments/pilot/core.py","36-37"):["OPENER_IDS","OPENER_PROMPTS"],
("experiments/pilot/pilot.py","208"):["s % 50"],("experiments/pilot/core.py","275"):["def heldout_acc"],("experiments/pilot/core.py","38"):["HELDOUT"],
("experiments/pilot/pilot.py","41"):["def stage1"],("experiments/pilot/pilot.py","84-85"):["polyfit"],
("experiments/pilot/pilot.py","28-30"):["LRS","SLOPE_MIN","CAL_STEPS"],("experiments/pilot/pilot.py","90-98"):["chosen"],
("experiments/pilot/pilot.py","101-107"):["peak","sec"],("experiments/pilot/core.py","69-83"):["RUN_SEED","def configure"],
("experiments/pilot/core.py","34"):["TRAIN_RANGE"],("experiments/pilot/core.py","72"):["PROMPT_ORDER"],("experiments/pilot/core.py","95"):["def step_prompts"],
}
bad=0
def get(path,span):
    a,b=(span.split("-")+[span])[:2] if "-" in span else (span,span)
    a,b=int(a),int(b)
    L=open(ROOT+path,encoding="utf-8").read().split("\n")
    return "\n".join(L[a-1:b+0]) , a,b
missing=[c for c in cites if c not in EXP and not c[0].startswith("tests/")]
print("citations:",len(cites),"| no expectation entry:",missing)
for (path,span),subs in EXP.items():
    txt,a,b=get(path,span)
    for s in subs:
        if s not in txt:
            bad+=1; print("FAIL",path,span,"expected",repr(s),"| line text:",txt[:120].replace("\n"," / "))
print("checked entries:",len(EXP),"failures:",bad)
sys.exit(1 if (bad or missing) else 0)
