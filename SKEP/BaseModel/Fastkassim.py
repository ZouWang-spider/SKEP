import SKEP.FastKASSIM.fkassim.FastKassim as fkassim

# # fkassim.download()
FastKassim = fkassim.FastKassim(fkassim.FastKassim.LTK)


#两个句子使用
score1 = FastKassim.compute_similarity("It 's so nice to look at and the keys are easy to type with.", "The staff is very sharp and they look good too.")
print(score1)



# #两个文档中的句子使用
# doc1 = """Great room in a  nice buliding"""
# doc2 = """Great book in a  horrible topic"""
#
# # parse document into list of parse trees
# # defaults to use FastKassim's parser and tokenizer
# doc1_parsed = FastKassim.parse_document(doc1)
# doc2_parsed = FastKassim.parse_document(doc2)
#
# # compute similarity score directly from the parsed trees
# # notice that this step will be very fast due to the usage of kernels!
# score = FastKassim.compute_similarity_preparsed(doc1_parsed, doc2_parsed)
# print(score)


# #从原领域读取文件
# from SKEP.DataProcess.Dataprocess_v2 import process_dataset
# import SKEP.FastKASSIM.fkassim.FastKassim as fkassim
#
# # 加载 FastKassim 工具
# FastKassim = fkassim.FastKassim(fkassim.FastKassim.LTK)
#
# # 处理 source 和 target 数据集
# source_datasets = r"E:\PythonProject2\SSRP\Dataset\triplet_datav2\14lap\train_triplets.txt"
# target_datasets = r"E:\PythonProject2\SSRP\Dataset\triplet_datav2\14res\test_triplets.txt"
#
# source_dataset = process_dataset(source_datasets)
# target_dataset  = process_dataset(target_datasets)
#
# # 输出文件路径
# output_file = r"/SKEP\Cross_doamin_pair\14lap_to_14res.txt"
#
# # 打开文件准备写入
# with open(output_file, "a", encoding="utf-8") as f_out:
#     # 遍历 source 数据集
#     for source_sentence, source_tokens, source_target_sequence, source_mask_ao in source_dataset:
#         max_score = -1
#         best_target_sentence = None
#
#         # 遍历 target 数据集，计算句法相似度
#         for target_sentence, _, _, _ in target_dataset:
#
#             score = FastKassim.compute_similarity(source_sentence, target_sentence)
#             if score > max_score:
#                 max_score = score
#                 best_target_sentence = target_sentence
#
#         # 将 source_sentence、best_target_sentence、score 写入文件，三行一组
#         f_out.write(source_sentence.strip() + "\n")
#         f_out.write(str(source_target_sequence) + "\n")
#         f_out.write(str(source_mask_ao) + "\n")
#         f_out.write(best_target_sentence.strip() + "\n")
#         f_out.write(f"{max_score:.5f}" + "\n")  # 保留5位小数
#         print('A Pair Sentences has been written.')