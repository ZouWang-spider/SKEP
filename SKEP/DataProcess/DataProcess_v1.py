import re
import ast

def convert_dataset_to_triplet_format_in_memory(input_path):
    """
    将带有T-POS/TT-POS与S/SS标签的数据集，转换为三元组形式（内存版，不写入文件）
    返回：[(sentence, triplets), ...]
    """
    dataset_converted = []

    with open(input_path, "r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue

            parts = line.strip().split("####")
            if len(parts) != 3:
                continue

            sentence = parts[0].strip()
            aspect_part = parts[1].strip()
            opinion_part = parts[2].strip()

            aspect_pairs = [p.split('=') for p in aspect_part.split()]
            opinion_pairs = [p.split('=') for p in opinion_part.split()]

            tokens = [w for w, _ in aspect_pairs]
            aspect_labels = [l for _, l in aspect_pairs]
            opinion_labels = [l for _, l in opinion_pairs]

            # === 提取方面词 ===
            aspects = {}
            for i, label in enumerate(aspect_labels):
                if label == "O":
                    continue
                match = re.match(r"^(T+)-(\w+)$", label)
                if match:
                    gid = len(match.group(1))
                    sentiment = match.group(2).upper()
                    if gid not in aspects:
                        aspects[gid] = {"idx": [], "sentiment": sentiment}
                    aspects[gid]["idx"].append(i)

            # === 提取观点词 ===
            opinions = {}
            for i, label in enumerate(opinion_labels):
                if label == "O":
                    continue
                match = re.match(r"^(S+)$", label)
                if match:
                    gid = len(match.group(1))
                    if gid not in opinions:
                        opinions[gid] = {"idx": []}
                    opinions[gid]["idx"].append(i)

            # === 匹配三元组 ===
            triplets = []
            group_ids = sorted(set(list(aspects.keys()) + list(opinions.keys())))

            for gid in group_ids:
                if gid not in aspects or gid not in opinions:
                    continue
                aspect_idx = aspects[gid]["idx"]
                opinion_idx = opinions[gid]["idx"]
                sentiment = aspects[gid]["sentiment"]
                triplets.append((aspect_idx, opinion_idx, sentiment))

            # 将转换结果存入内存列表
            dataset_converted.append((sentence, triplets))

    print(f"✅ 转换完成！共 {len(dataset_converted)} 条数据")
    return dataset_converted


def normalize_contractions(text):
    # 替换常见英语缩写为完整形式
    contractions = {
        r"\' m\b": "am",
        r"\' re\b": "are",
        r"\' ve\b": "have",
        # r"n\' t\b": "not",
        r"\' ll\b": "will",
        r"\' d\b": "would",
        r"\' s\b": "is",  # 注意：这也可能是所有格's，根据任务可以选择去掉这条
        r"’ m\b": "am",  # smart quote versions
        r"’ re\b": "are",
        r"’ ve\b": "have",
        r"didn ' t\b": "did not",
        r"isn ' t\b": "is not",
        r"don ' t\b": "do not",
        r"wouldn ' t\b": "would not",
        r"can ' t\b": "can not",
        r"doesn ' t\b": "does not",
        r"wasn ' t\b": "was not",
        r"n ' t\b": " not",
        r"ca n ' t\b": "can not",
        r"shouldn ' t\b": "should not",
        r"haven ' t": "have not",
        r"' t\b": "not",
        r"’ ll\b": "will",
        r"’ d\b": "would",
        r"' s\b": "is",
    }

    for pattern, repl in contractions.items():
        text = re.sub(pattern, repl, text)
    return text



def process_dataset_from_memory(dataset_converted):
    dataset = []
    position = []
    ssep_token = '[SSEP]'

    for sentence, triplets in dataset_converted:
        sentence = normalize_contractions(sentence)
        tokens = sentence.split()

        triplet_strs = []
        triplet_matrix_labels = []
        mask_ao = []


        for (aspect_idx, opinion_idx, sentiment) in triplets:
            aspect_terms = " ".join(tokens[i] for i in aspect_idx)
            opinion_terms = " ".join(tokens[i] for i in opinion_idx)
            sentiment_label = {
                'POS': 'positive',
                'NEG': 'negative',
                'NEU': 'neutral'
            }.get(sentiment.upper(), sentiment.lower())

            triplet_strs.append(f"[A] {aspect_terms} [O] {opinion_terms} [S] {sentiment_label}")

            mask_ao.append((aspect_idx, opinion_idx))

        target_sequence = f" {ssep_token} ".join(triplet_strs)


        dataset.append((sentence, tokens, target_sequence, mask_ao))

    return dataset



#################################  Test  ##################################
input_path = r"D:\Project\SSRP\Dataset\triplet_datav1\14lap\train.txt"
converted_data = convert_dataset_to_triplet_format_in_memory(input_path)
dataset = process_dataset_from_memory(converted_data)

for sentence, tokens, target_sequence, mask_ao in dataset:
    print("Sentence:", sentence)
    print("Tokens:", tokens)
    print("target_sequence",target_sequence)
    print("mask_ao:", mask_ao)




