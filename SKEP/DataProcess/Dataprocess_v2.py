import re
import ast
import nltk
import numpy as np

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


#ASTE_dataV2数据集预处理
def process_dataset(file_path):
    dataset = []
    ssep_token = '[SSEP]'
    position = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue

            # 拆分句子和三元组部分
            sentence_part, triplet_part = line.strip().split("####")
            sentence = normalize_contractions(sentence_part.strip())

            # 用简单的空格切词（可替换成tokenizer）
            tokens = sentence.split()

            # 将三元组部分转换为Python对象
            triplets = ast.literal_eval(triplet_part.strip())

            triplet_strs = [] # 用于target_sequence
            mask_ao = []  # 存储aspect和opinion位置信息

            # 统计 aspect -> opinion, opinion -> aspect 映射，用于 multi_label
            aspect_to_opinions = {}
            opinion_to_aspects = {}

            for (aspect_idx, opinion_idx, sentiment) in triplets:

                # 更新映射
                a_key = tuple(aspect_idx)
                o_key = tuple(opinion_idx)
                aspect_to_opinions.setdefault(a_key, []).append(o_key)
                opinion_to_aspects.setdefault(o_key, []).append(a_key)


                # 提取对应词
                aspect_terms = " ".join(tokens[i] for i in aspect_idx)
                opinion_terms = " ".join(tokens[i] for i in opinion_idx)

                # 映射情感标签
                sentiment_label = {
                    'POS': 'positive',
                    'NEG': 'negative',
                    'NEU': 'neutral'
                }.get(sentiment.upper(), sentiment.lower())

                # (1) target_sequence 构造
                triplet_strs.append(f"[A] {aspect_terms} [O] {opinion_terms} [S] {sentiment_label}")


                # (3) aspect-opinion 位置索引
                mask_ao.append((aspect_idx, opinion_idx))


            # 用 [SSEP] 分割多个三元组
            target_sequence = f" {ssep_token} ".join(triplet_strs)
            index_list = []
            offset = 0

            for triplet_text in triplet_strs:
                sub_tokens = triplet_text.split()
                try:
                    a_start = offset + sub_tokens.index('[A]') + 1
                    a_end = offset + sub_tokens.index('[O]') - 1

                    o_start = offset + sub_tokens.index('[O]') + 1
                    o_end = offset + sub_tokens.index('[S]') - 1

                    s_start = offset + sub_tokens.index('[S]') + 1
                    s_end = offset + len(sub_tokens) - 1

                    index_list.append({
                        "aspect_idx": (a_start, a_end),
                        "opinion_idx": (o_start, o_end),
                        "sentiment_idx": (s_start, s_end)
                    })

                except ValueError:
                    continue

                # 更新偏移量，+1 是 [SSEP] 的 token
                offset += len(sub_tokens) + 1


            dataset.append((sentence, tokens, target_sequence, mask_ao))


    return dataset



###############################  Test ################################
# file_path = r"D:\Project\SKEP\Dataset\triplet_datav2\14lap\train_triplets.txt"
# dataset = process_dataset(file_path)
# for sentence, tokens, target_sequence, mask_ao in dataset:
#     print(sentence)
#     print(tokens)
#     print(target_sequence)
#     print(mask_ao)













