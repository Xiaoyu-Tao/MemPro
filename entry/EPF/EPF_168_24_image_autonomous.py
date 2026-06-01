# filename: run_epf_batch_autonomous.py
from concurrent.futures import ThreadPoolExecutor, as_completed
from main.EPF.EPF_main_few_shot_reasoning_autonomous import EPF_main_few_shot_reasoning
from tqdm import tqdm
import pandas as pd
import os
from dotenv import load_dotenv

load_dotenv()

data_name = 'PJM'
look_back, pred_window = 168, 24
api_key = os.getenv("OPENAI_API_KEY")
max_workers = 5    # 并发线程数


def run_task(i, attr):
    EPF_main_few_shot_reasoning(
        data_name,
        attr,
        look_back,
        pred_window,
        i,
        api_key=api_key,
        temperature=0.6,
        top_p=0.7,
        use_summary=True,
        _vision_analysis=True,
    )


if __name__ == "__main__":
    attrs = ['OT']
    data_path = f'./datasets/{data_name}.csv'
    df = pd.read_csv(data_path)
    start_idx = int(len(df) * 0.8) - look_back
    end_idx = int(len(df))
    end = look_back + pred_window
    stride = 24
    max_start = end_idx - end + 1
    starts = list(range(start_idx, max_start, stride))
    sample_count = len(starts)
    num_samples = int(os.getenv("MEMCAST_NUM_SAMPLES", "120"))
    tasks = [(i, attr) for attr in attrs for i in range(0, num_samples)]

    errors = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_task, *p) for p in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="EFP jobs with image", ncols=100):
            try:
                fut.result()
            except Exception as e:
                errors.append(str(e))

    done_cnt = len(futures) - len(errors)
    print(f"\n✅ finished: {done_cnt}/{len(futures)}")
    if errors:
        print(f"❌ errors: {len(errors)} (showing first 5)")
        for msg in errors[:5]:
            print("  -", msg)

