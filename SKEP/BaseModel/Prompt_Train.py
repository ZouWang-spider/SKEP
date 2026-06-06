
def build_prompt(source_sentence, source_dep_relations, source_constituent,
                best_target_sentence, target_dep_result, target_constituent):

   prompt_parts = []
   task_instruction = """Extract all (aspect, opinion, sentiment) triplets from the target using example, dependency, and constituent relations. # Output format: [A] X [O] Y [S] Z [SSEP], where [SSEP] separates multiple triplets."""

   # --- 1. Task instruction ---
   prompt_parts.append(f"{task_instruction}")
   # --- 2. Target sentence ---
   prompt_parts.append(f"Target: {source_sentence}")
   # --- 3. Source dependency relations ---
   prompt_parts.append(f"Dependency: {source_dep_relations}")
   # --- 4. Source constituent relations ---
   prompt_parts.append(f"Constituent: {source_constituent}")
   # --- 5. Example sentence ---
   prompt_parts.append(f"Example: {best_target_sentence}")
   # --- 6. Retrieved dependency relations ---
   prompt_parts.append(f"Dependency: {target_dep_result}")
   # --- 7. Retrieved constituent relations ---
   prompt_parts.append(f"Constituent: {target_constituent}")

   # 拼接所有部分
   final_prompt = "\n".join(prompt_parts)

   return final_prompt




#########################  Test  ############################
import ast
from SKEP.BaseModel.Dependency import extract_source_dep_relations, extract_target_dep_relations
from SKEP.BaseModel.Constituent import source_constituent_features, target_constituent_features

file_path = r"/SKEP\Cross_doamin_pair\14lap_to_14res.txt"
with open(file_path, "r", encoding="utf-8") as f:
    lines = f.readlines()

#按照五行一个样本对的方式读取源-目标配对句子
for i in range(0, len(lines), 5):
    source_sentence = lines[i].strip()
    target_seq = lines[i+1].strip()
    mask_ao = lines[i+2].strip()
    best_target_sentence = lines[i+3].strip()
    sim_score = float(lines[i+4].strip())
    #将str进行类型转化
    mask_ao_obj = ast.literal_eval(mask_ao)
    tokens = source_sentence.split()

    #获取源领域句子的依存关系
    source_dep_relations = extract_source_dep_relations(source_sentence, mask_ao_obj)
    #检索目标句子的依存关系
    target_dep_result = extract_target_dep_relations(best_target_sentence, source_dep_relations)

    # 获取原句子的局部构成特征 & POS
    source_constituent = source_constituent_features(source_sentence, tokens, mask_ao_obj)
    # 检索目标句子的局部构成特征 & POS
    target_constituent = target_constituent_features(source_constituent, best_target_sentence)

    final_prompt = build_prompt(source_sentence, source_dep_relations, source_constituent, best_target_sentence, target_dep_result, target_constituent)
    print(final_prompt)









####Task_Instruction+Target_Sentence+Dependency_Relations+Constituent_Relations+Example_Sentence+Dependency_Retrieval+Constituent_Retrieval

############## 任务指令 ##################
# Task_Instruction = """Extract all (aspect, opinion, sentiment) triplets from the target using example, dependency, and constituent relations. # Output format: [A] X [O] Y [S] Z [SSEP], where [SSEP] separates multiple triplets."""
############## 源领域句子(源领域数据) ##############
# Target_Sentence = """Target: The food is great and authentic"""
############## 依存关系 #################
# Dependency_Relations = """Dependency: (food, nusbj, great), (great, conj, authentic)"""
############## 构成关系 #################
# Constituent_Relations = """Constituent: (ROOT, S, NP, NN, food), (ROOT, S, VP, ADJP, JJ, great), (ROOT, S, VP, ADJP, JJ, authentic)"""
############## 目标领域句子(目标领域数据) ##############
# Example_Sentence = """Example: This laptop is cheap and useful"""
############## 检索依存关系 ##############
# Dependency_Retrieval = """Dependency: (laptop, nusbj, cheap), (cheap, conj, useful)"""
############## 检索构成关系 ##############
# Constituent_Retrieval = """Constituent: (ROOT, S, NP, NN, laptop), (ROOT, S, VP, ADJP, JJ, cheap), (ROOT, S, VP, ADJP, JJ, useful)"""












