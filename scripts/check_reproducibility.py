"""저장된 가상 데이터와 학습 결과가 재현 가능하고 서로 맞는지 확인한다. 보고만 하며 아무것도 다시 만들거나 덮어쓰지 않는다.

실행: python scripts/check_reproducibility.py
- 가상 데이터: 생성기를 두 번 돌려 서로 같고 저장된 CSV와 글자 단위로 같은지
- 학습 결과: 이용자 ID가 데이터와 일치하는지, 시각·실행 시간 같은 흔들리는 값이 없는지
- 모델 재학습의 재현성(LightGBM, LSTM, Causal Forest)은 여기서 확인하지 않는다: 재학습이 필요하고 결과를 덮어쓴다.
"""
import io
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

VOLATILE_KEYS = ("time", "date", "elapsed", "runtime", "seconds", "timestamp", "duration")
GENERATED = {"weekly_logs": 0, "users": 1, "truth": 2}


def _csv_text(df):
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue()


def check_generator(root=ROOT):
    from ml import generate_data

    a, b = generate_data.generate(), generate_data.generate()
    rows = [("가상 데이터 생성기를 두 번 돌리면 같다", all(x.equals(y) for x, y in zip(a, b)))]
    for name, i in GENERATED.items():
        disk = (Path(root) / "data" / "synthetic" / f"{name}.csv").read_text(encoding="utf-8")
        rows.append((f"data/synthetic/{name}.csv 가 생성기 결과와 글자 단위로 같다", _csv_text(a[i]) == disk))
    return rows


def _keys(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield f"{path}/{k}"
            yield from _keys(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys(v, path)


def check_artifacts(root=ROOT):
    root = Path(root)
    art, syn = root / "artifacts", root / "data" / "synthetic"
    users = pd.read_csv(syn / "users.csv")
    ids = set(users.user_id)
    rows = []
    for name in ["predictions", "features", "shap_values", "effects", "lstm_weekly_risk"]:
        df = pd.read_csv(art / f"{name}.csv")
        rows.append((f"artifacts/{name}.csv 의 이용자가 데이터와 같다 ({len(df):,}행)",
                     set(df.user_id) == ids and not df.user_id.duplicated().any()))
    for name in ["classifier_metrics", "causal_metrics", "lstm_curve"]:
        data = json.loads((art / f"{name}.json").read_text(encoding="utf-8"))
        bad = [k for k in _keys(data) if any(v in k.rsplit("/", 1)[-1].lower() for v in VOLATILE_KEYS)]
        rows.append((f"artifacts/{name}.json 에 시각·실행 시간 같은 흔들리는 값이 없다", not bad))
    pred = pd.read_csv(art / "predictions.csv")
    rows.append(("위험도가 0~1 범위다", bool(pred.risk.between(0, 1).all())))
    return rows


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rows = check_generator() + check_artifacts()
    for text, ok in rows:
        print(f"[{'OK' if ok else 'DIFF'}] {text}")
    print("\n재학습 재현성은 확인하지 않았습니다 (재학습이 필요하며 artifacts/ 를 덮어씁니다).")
    return 0 if all(ok for _, ok in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
