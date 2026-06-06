import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import SKEP.FastKASSIM.fkassim.FastKassim as fkassim
from SKEP.DataProcess.Dataprocess_v2 import process_dataset


FastKassim = fkassim.FastKassim(fkassim.FastKassim.LTK)

# -------------------------
# 每个 source 句子在一个进程中计算最佳匹配
# -------------------------
def compute_best_target_for_source(source_item, target_dataset):
    source_sentence, src_tokens, source_target_sequence, source_mask_ao = source_item

    max_score = -1
    best_target_sentence = None

    for target_sentence, _, _, _ in target_dataset:
        score = FastKassim.compute_similarity(source_sentence, target_sentence)
        if score > max_score:
            max_score = score
            best_target_sentence = target_sentence

    return (
        source_sentence,
        source_target_sequence,
        source_mask_ao,
        best_target_sentence,
        max_score
    )


# -------------------------
# 主逻辑（多进程版本）
# -------------------------
def run_parallel_matching(
    source_datasets,
    target_datasets,
    output_file,
    num_workers=8
):
    # 加载数据集
    source_dataset = process_dataset(source_datasets)
    target_dataset = process_dataset(target_datasets)

    print(f"Loaded {len(source_dataset)} source samples")
    print(f"Loaded {len(target_dataset)} target samples")
    print(f"Using {num_workers} processes for parallel matching")

    results = []

    # 使用多进程
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = []
        for src_item in source_dataset:
            futures.append(
                executor.submit(
                    compute_best_target_for_source,
                    src_item,
                    target_dataset
                )
            )

        # 主进程统一写入文件
        with open(output_file, "a", encoding="utf-8") as f_out:
            for fut in as_completed(futures):
                source_sentence, source_target_sequence, source_mask_ao, best_target_sentence, score = fut.result()

                f_out.write(source_sentence + "\n")
                f_out.write(str(source_target_sequence) + "\n")
                f_out.write(str(source_mask_ao) + "\n")
                f_out.write(best_target_sentence + "\n")
                f_out.write(f"{score:.5f}\n")

                print("A Pair Sentence has been written.")


# -------------------------
# 启动入口
# -------------------------
if __name__ == "__main__":
    source_datasets = r"E:\PythonProject2\SSRP\Dataset\triplet_datav2\14lap\train_triplets.txt"
    target_datasets = r"E:\PythonProject2\SSRP\Dataset\triplet_datav2\14res\test_triplets.txt"
    output_file = r"/SKEP\Cross_doamin_pair\14lap_to_14res.txt"

    run_parallel_matching(
        source_datasets=source_datasets,
        target_datasets=target_datasets,
        output_file=output_file,
        num_workers=8   # 建议：CPU 核心数
    )
