from stanfordcorenlp import StanfordCoreNLP
import re

nlp = StanfordCoreNLP('D:/StanfordCoreNLP/stanford-corenlp-4.5.4')

#constituent_tree的字符串类型转化为元祖类型
def parse_to_tuple(s):
    # 去掉多余的换行符和空格
    s = s.replace('\r', '').replace('\n', '').strip()

    # 递归解析括号树的函数
    if not s.startswith('('):
        return s
    s = s[1:-1].strip()  # 去掉外层括号
    space_idx = s.find(' ')
    label = s[:space_idx]  # 提取当前节点的标签
    rest = s[space_idx + 1:].strip()  # 剩下部分
    children = []
    while rest:
        if rest.startswith('('):
            # 找到匹配的右括号
            open_brackets = 0
            for i, char in enumerate(rest):
                if char == '(':
                    open_brackets += 1
                elif char == ')':
                    open_brackets -= 1
                if open_brackets == 0:
                    # 完整子树
                    children.append(parse_to_tuple(rest[:i + 1]))
                    rest = rest[i + 1:].strip()
                    break
        else:
            # 处理单词或词性
            if ' ' in rest:
                word, rest = rest.split(' ', 1)
                children.append(word.strip())
            else:
                children.append(rest.strip())
                rest = ''
    return (label, *children)

# 提取元组中的元素并转换为两个列表
def edges_to_tuples(edge_list):
    # 使用 zip 解压元组并创建两个列表
    u, v = zip(*edge_list)
    return list(u), list(v)



###########################构成树边关系(构成节点，构成节点)(构成节点，单词节点)###############################
def parse_tree_to_edges(parse_tree):
    """
    解析构成树，提取构成节点与构成节点之间的边关系，以及构成节点与单词节点之间的边关系。
    返回两种边关系字典：word_to_dep (构成节点与构成节点之间)，word_to_pos (构成节点与单词节点之间)，
    同时返回构成节点的映射。
    """
    struct_to_struct = []
    struct_to_word = []
    struct_mapping = {}  # 用于保存构成节点的映射

    def add_edges_from_subtree(subtree, parent=None, parent_type='struct'):
        # 解析子树并添加边到图
        if isinstance(subtree, str):
            # 叶子节点（单词），如果是单词，不需要添加边
            return
        label = subtree[0]
        if len(subtree) == 2 and isinstance(subtree[1], str):
            # 叶子节点（单词）
            word = subtree[1]
            word_id = len(nodes['word'])
            nodes['word'].append(word_id)
            node_labels['word'].append(word)
            if parent is not None:
                struct_to_word.append((parent, word_id))  # 构成节点与单词节点的关系
        else:
            # 内部节点（构成节点）
            if label not in struct_mapping:
                node_id = len(nodes['struct'])
                nodes['struct'].append(node_id)
                node_labels['struct'].append(label)
                struct_mapping[label] = node_id  # 将构成节点映射到唯一ID
            node_id = struct_mapping[label]  # 获取该构成节点的ID
            if parent is not None:
                struct_to_struct.append((parent, node_id))  # 构成节点与构成节点的关系
            for child in subtree[1:]:
                add_edges_from_subtree(child, node_id)
    # 初始化节点集合
    nodes = {'struct': [], 'word': []}
    node_labels = {'struct': [], 'word': []}
    # 解析构成树
    add_edges_from_subtree(parse_tree)

    struct_to_struct = edges_to_tuples(struct_to_struct)
    struct_to_word = edges_to_tuples(struct_to_word)
    return struct_to_struct, struct_to_word, struct_mapping



#获取源句子的局部构成关系
def source_constituent_features(source_sentence, tokens, ao_pair):

    #将构成特征解析为元祖数据结构
    constituent_tree = nlp.parse(source_sentence)
    tree_tuple = parse_to_tuple(constituent_tree)

    # 1. 兼容解析 ao_pair：支持 tuple, list, [([a],[o])], 多个 AO pair 等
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

    # 2. 遍历 constituency tree，构建 word_index → (phrase, POS, word)
    index = 0
    word_info_map = {}
    def traverse(node, parent_phrase=None):
        nonlocal index
        if isinstance(node, tuple):
            label = node[0]
            children = node[1:]
            # pre-terminal (POS, word)
            if len(children) == 1 and isinstance(children[0], str):
                pos = label
                word = children[0]
                if index < len(tokens):
                    word_info_map[index] = (parent_phrase, pos, word)
                index += 1
            else:
                # phrase node
                for child in children:
                    traverse(child, label)
    traverse(tree_tuple)

    # 3. 根据 ao_pairs 获取 local constituent features
    results = []
    for (a_nodes, o_nodes) in ao_pairs:
        a_nodes = [int(x) for x in a_nodes]
        o_nodes = [int(x) for x in o_nodes]
        for idx in a_nodes + o_nodes:
            if idx in word_info_map:
                phrase, pos, word = word_info_map[idx]
                results.append((phrase, pos, word))
            else:
                # 超出 tree 范围的 fallback
                word = tokens[idx] if idx < len(tokens) else "<OUT>"
                results.append(("UNK", "UNK", word))
    return results






def flatten_constituent_with_parent(tree):
    flat = []
    label = tree[0]
    for child in tree[1:]:
        if isinstance(child, tuple) and isinstance(child[0], str):
            # child 是一个子树  e.g. ('NP', (...))
            child_label = child[0]
            # 递归加入下层
            flat.extend(flatten_constituent_with_parent(child))

            # 如果子树的子孙里有词，需要记录父→子
            # 不记录 (label, child_label, None)，只在词节点处理
        else:
            continue
    # 找到所有词节点（POS, word）
    for child in tree[1:]:
        if isinstance(child, tuple) and len(child) == 2 and isinstance(child[1], str):
            pos, word = child
            flat.append((tree[0], pos, word))

    return flat


#检索目标句子的局部构成特征
def target_constituent_features(source_features, best_target_sentence):

    #将目标句子的构成树转化为元祖结构类型
    target_tree = nlp.parse(best_target_sentence)
    target_tree_tuple = parse_to_tuple(target_tree)

    # 取 (Parent, Child)
    patterns = set((p, c) for (p, c, w) in source_features)

    # 取所有 Child POS
    pos_tags = set(c for (_, c, _) in source_features)

    # 展平目标构成树
    flat_target = flatten_constituent_with_parent(target_tree_tuple)

    # 第一阶段：严格匹配 (ParentTag, ChildTag)
    strict_matches = []
    for (p, c, w) in flat_target:
        if (p, c) in patterns:
            strict_matches.append((p, c, w))

    # 如果严格匹配有结果，直接返回
    if strict_matches:
        return strict_matches

    # 第二阶段：退化匹配，仅匹配 ChildTag (POS)
    pos_matches = []
    for (p, c, w) in flat_target:
        if c in pos_tags:
            pos_matches.append(("POS_MATCH", c, w))

    return pos_matches  # 即使为空也返回空




################################# Test  ##########################################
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
#     tokens = source_sentence.split()
#
#     #获取原句子的局部构成特征 & POS
#     source_constituent = source_constituent_features(source_sentence, tokens, mask_ao_obj)
#     print("source_constituent", source_constituent)
#
#     #检索目标句子的局部构成特征 & POS
#     target_constituent = target_constituent_features(source_constituent, best_target_sentence)
#     print("target_constituent", target_constituent)




############################## Parse #############################
# The food is great and authentic & This laptop is cheap and useful


# only good thing is the graphics quality .
# [A] graphics quality [O] good [S] positive
# [([5, 6], [1])]
# The avocado salad is a personal fave .
# 0.78975

# nlp = StanfordCoreNLP('D:/StanfordCoreNLP/stanford-corenlp-4.5.4')
# The mouse is smooth.
# sentence ="The staff is very sharp and they look good too ."
sentence ="The environmental noise level is unbearable."
pos_tags = nlp.pos_tag(sentence)
print(pos_tags)
constituent_tree = nlp.parse(sentence)
#构成树类型转化，字符串转化为元祖
constituent_tree = parse_to_tuple(constituent_tree)
print(constituent_tree)


#构成树可视化
from nltk.tree import Tree
# 将构成树字符串转换为 NLTK 的 Tree 对象
nltk_tree = Tree.fromstring(nlp.parse(sentence).strip())
# 绘制树状结构
nltk_tree.draw()

