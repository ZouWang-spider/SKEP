def construct_prompt(sentence):
   Task_Instruction = """Extract all (aspect, opinion, sentiment) triplets from the target using example, dependency, and constituent relations. Output format: [A] X [O] Y [S] Z [SSEP], where [SSEP] separates multiple triplets."""

   #输入的目标句子 (源领域数据)
   Target_Sentence = """Target: The food is great and authentic"""

   #解析得到的依存关系
   Dependency_Relations = """Dependency: (food, nusbj, great), (great, conj, authentic)"""

   #解析得到的构成关系
   Constituent_Relations = """Constituent: (ROOT, S, NP, NN, food), (ROOT, S, VP, ADJP, JJ, great), (ROOT, S, VP, ADJP, JJ, authentic)"""

   #样例句子,用于辅助构建关系的样例句子 (目标领域数据)
   Example_Sentence = """Example: This laptop is cheap and useful"""

   #相似性检索得到的依存关系
   Dependency_Retrieval = """Dependency: (laptop, nusbj, cheap), (cheap, conj, useful)"""

   #相似性检索得到的构成关系
   Constituent_Retrieval = """Constituent: (ROOT, S, NP, NN, laptop), (ROOT, S, VP, ADJP, JJ, cheap), (ROOT, S, VP, ADJP, JJ, useful)"""

   prompt_template = f"""{Task_Instruction} {sentence} {Dependency_Relations} {Constituent_Relations} {Example_Sentence} {Dependency_Retrieval} {Constituent_Retrieval}"""

   return prompt_template

#########################  Test  ############################
prompt = construct_prompt("This food is great and drinks are fine.")
print(prompt)


#
word_count = len(prompt.split())
print(word_count)


Output_Template = """"[A] food [O] great [S] positive [SSEP] [A] food [O] authentic [S] positive"""





