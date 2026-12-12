"""장기 기억의 1주기(가상)를 만든다: 처음 규칙으로 추천 → 25% 보류 → 14일 뒤 결과 시뮬레이션.

실제 발송 기록이 아니다. 실행: python -m ml.make_memory_seed
"""
import shutil
import tempfile
from pathlib import Path

from churn_agent import agent, config, memory


def main():
    memory.SEED_PATH.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        config.LOG_DIR = Path(tmp)  # 앱에서 쌓인 기록과 섞이지 않게
        agent.run_next_cycle(seed=config.SEED)
        shutil.copy(memory.outcomes_path(), memory.SEED_PATH)
    s = memory.cycle_summary(1)
    print("대상", s["n"], "전체", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s["overall"].items()})
    for name, r in s["by_support"].items():
        print(name, r["n_treated"], r["n_holdout"], r["diff"] and round(r["diff"], 3))


if __name__ == "__main__":
    main()
