import nltk
import dgl
import torch
import networkx as nx
from supar import Parser


#使用BiAffine对句子进行处理得到arcs、rels、probs
def BiAffine(sentence):
      tokens = nltk.word_tokenize(sentence)

      parser = Parser.load('E:/BiAffine/ptb.biaffine.dep.lstm.char')  # 'biaffine-dep-roberta-en'解析结果更准确
      dataset = parser.predict([tokens], prob=True, verbose=True)

      #dependency feature
      rels = dataset.rels[0]
      # print(f"arcs:  {dataset.arcs[0]}\n"
      #       f"rels:  {dataset.rels[0]}\n"
      #       f"probs: {dataset.probs[0].gather(1, torch.tensor(dataset.arcs[0]).unsqueeze(1)).squeeze(-1)}")

      # 构建句子的图，由弧-->节点
      arcs = dataset.arcs[0]  # 边的信息
      edges = [i + 1 for i in range(len(arcs))]
      for i in range(len(arcs)):
            if arcs[i] == 0:
                  arcs[i] = edges[i]

      # 将节点的序号减一，以便适应DGL graph从0序号开始
      arcs = [arc - 1 for arc in arcs]
      edges = [edge - 1 for edge in edges]
      graph = (arcs, edges)

      # Create a DGL graph
      text_graph = torch.tensor(graph)

      # 创建一个有权图
      G = nx.Graph()
      for i, j in zip(arcs, edges):
            G.add_edge(i, j, weight=1)

      return tokens, text_graph, G, rels


#构建依存图结构
def build_graph_from_text_graph(text_graph, rels):
    parents = list(text_graph[0])
    childs = list(text_graph[1])
    if not (len(parents) == len(childs) == len(rels)):
        raise ValueError("text_graph and rels length mismatch")

    G_direct = nx.DiGraph()
    G_undir = nx.Graph()

    for p, c, r in zip(parents, childs, rels):
        p = int(p); c = int(c)
        # 添加节点以防缺失
        G_direct.add_node(p); G_direct.add_node(c)
        # 有向边，附带关系属性
        G_direct.add_edge(p, c, rel=r)
        # 无向图用于最短路径计算
        G_undir.add_edge(p, c)
    return G_direct, G_undir



#从源句子中抽取依存关系： (方面词, 依存关系, 观点词)
def extract_source_dep_relations(sentence, ao_pair):
    # 解析 BiAffine 输出
    tokens, text_graph, G_placeholder, rels = BiAffine(sentence)
    # 构建 directed/undirected graph
    G_direct, G_undir = build_graph_from_text_graph(text_graph, rels)
    # 解析 ao_pair
    if isinstance(ao_pair, tuple):
        ao_pairs = [ao_pair]
    elif isinstance(ao_pair, list):
        if len(ao_pair) > 0 and isinstance(ao_pair[0], tuple):
            ao_pairs = ao_pair
        elif len(ao_pair) == 1 and isinstance(ao_pair[0], (list, tuple)):
            first = ao_pair[0]
            if isinstance(first, tuple):
                ao_pairs = [first]
            elif isinstance(first, list) and len(first) == 2:
                ao_pairs = [tuple(first)]
            else:
                raise ValueError(f"Unrecognized AO entry: {first}")
        else:
            raise ValueError(f"Unsupported ao_pair format: {ao_pair}")
    else:
        raise ValueError(f"Invalid ao_pair type: {type(ao_pair)}")
    relations = []
    seen = set()  # 去重用

    # --- 获取依存关系辅助函数 ---
    def get_dep(u, v):
        if G_direct.has_edge(u, v):
            return (tokens[v], G_direct[u][v]['rel'], tokens[u])
        if G_direct.has_edge(v, u):
            return (tokens[u], G_direct[v][u]['rel'], tokens[v])
        return None

    # --- 最短路径辅助函数 ---
    def get_path_rels(u, v):
        try:
            path = nx.shortest_path(G_undir, u, v)
        except:
            return []
        rel_seq = []
        for x, y in zip(path[:-1], path[1:]):
            dep = get_dep(x, y)
            if dep:
                rel_seq.append(dep)
        return rel_seq

    # ------- 主逻辑 -------
    for (a_nodes, o_nodes) in ao_pairs:
        # 转为 int
        a_nodes = [int(x) for x in a_nodes]
        o_nodes = [int(x) for x in o_nodes]
        # ---- 1) 处理 aspect 内部多词依存 ----
        for i in range(len(a_nodes)):
            for j in range(i+1, len(a_nodes)):
                dep = get_dep(a_nodes[i], a_nodes[j])
                if dep and dep not in seen:
                    relations.append(dep)
                    seen.add(dep)
        # ---- 2) 处理 aspect-opinion pair ----
        for a in a_nodes:
            for o in o_nodes:
                dep = get_dep(a, o)
                if dep:
                    if dep not in seen:
                        relations.append(dep)
                        seen.add(dep)
                else:
                    # 最短路径
                    path_rels = get_path_rels(a, o)
                    for pr in path_rels:
                        if pr not in seen:
                            relations.append(pr)
                            seen.add(pr)
    return relations


#从目标句子中检索依存关系：(方面词, 依存关系, 观点词)
def extract_target_dep_relations(target_sentence, source_relations):
    # 1. 从源依存关系列表中提取依存关系类型
    rel_types = set([rel for (_, rel, _) in source_relations])
    # 2. BiAffine 解析目标句子
    tokens, text_graph, G_placeholder, rels = BiAffine(target_sentence)
    # 3. 构建依存图
    G_direct, G_undir = build_graph_from_text_graph(text_graph, rels)
    # 4. 搜索目标句子中的依存关系
    target_dep_result = []
    seen = set()
    for u, v in G_direct.edges():
        rel = G_direct[u][v]['rel']
        # 如果依存关系类型被源句子包含
        if rel in rel_types:
            child = tokens[v]
            parent = tokens[u]
            triple = (child, rel, parent)
            if triple not in seen:
                target_dep_result.append(triple)
                seen.add(triple)

    return target_dep_result



############################################## Test ###########################################
# import ast
# file_path = r"E:\PythonProject2\SKEP\Cross_doamin_pair\14lap_to_14res.txt"
# with open(file_path, "r", encoding="utf-8") as f:
#     lines = f.readlines()
#
# # 每 5 行读取一个样本
# for i in range(0, len(lines), 5):
#     source_sentence = lines[i].strip()
#     target_seq = lines[i+1].strip()
#     mask_ao = lines[i+2].strip()
#     best_target_sentence = lines[i+3].strip()
#     sim_score = float(lines[i+4].strip())
#     #将str进行类型转化
#     mask_ao_obj = ast.literal_eval(mask_ao)
#
#     #获取源领域句子的依存关系
#     source_dep_relations = extract_source_dep_relations(source_sentence, mask_ao_obj)
#     print(source_dep_relations)
#     #检索目标句子的依存关系
#     target_dep_result = extract_target_dep_relations(best_target_sentence, source_dep_relations)
#     print(target_dep_result)


# It 's so nice to look at and the keys are easy to type with .
# [A] keys [O] easy [S] positive [SSEP] [A] look [O] nice [S] positive
# [([9], [11]), ([5], [3])]
# The staff is very sharp and they look good too .
# 0.76872


################################ Parse ###################################
sentence = "Decor is nice though service can be spotty"
tokens, text_graph, G, rels= BiAffine(sentence)
print(tokens)       #['The', 'battery', 'life', 'is', 'good', '.']
print(text_graph)   #tensor([[2, 2, 4, 4, 4, 4],[0, 1, 2, 3, 4, 5]])
print(G)            #Graph with 6 nodes and 6 edges
print(rels)         #['det', 'nn', 'nsubj', 'cop', 'root', 'punct']
