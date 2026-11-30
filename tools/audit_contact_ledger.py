"""Check published contact subgroup aggregates against a locally held scored ledger."""
import argparse
import json
from pathlib import Path

from preexperiment.contracts import require, thaw


def frozen_regression(scored):
    rows=scored["score_rows"]
    r=[x for x in rows if x["period"]=="late" and x["mode"]==1 and x["y"] in (0,1) and x["w"]>0]
    den=sum(x["w"] for x in r)
    rates=[100*sum(x["w"]*(x["y"] if k=="observed" else x["pred"][k]) for x in r)/den
           for k in ("observed","F1","F3")]
    a,b="rate_balanced_BF13_clip","rate_balanced_F13_clip"
    changes=[sum(abs(x["pred"][a]-x["pred"][b])>1e-12 for x in rows if x["period"]==p) for p in ("early","late")]
    shifts=[x["pred"][a]-x["pred"]["F1"] for x in r]
    down,up=sum(d < -1e-12 for d in shifts),sum(d>1e-12 for d in shifts)
    require((len(r),[round(x,3) for x in rates],changes,down,up)==
            (308,[10.937,8.446,5.383],[9,0],74,0),"frozen ledger regression failed")
    return dict(late_pre_face_to_face=len(r),weighted_pct=dict(zip(("observed","F1","F3"),rates)),
                weight_sum=den,early_late_changed=changes,down_vs_F1=down,up_vs_F1=up,tolerance=1e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored", type=Path)
    args = parser.parse_args()
    print(json.dumps(frozen_regression(thaw(args.scored)), indent=2))
