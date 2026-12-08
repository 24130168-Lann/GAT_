import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# ==========================================
# 1. Đọc dữ liệu cạnh
# ==========================================

edges = pd.read_csv(
    "Data_Fi/elliptic_txs_edgelist.csv"
)

print("Đọc dữ liệu thành công!")
print(edges.head())

# ==========================================
# 2. Tạo đồ thị có hướng
# ==========================================

G = nx.from_pandas_edgelist(
    edges,
    source="txId1",
    target="txId2",
    create_using=nx.DiGraph()
)

print("\n=====thông tin của đồ thị  =====")
print("Số node:", G.number_of_nodes())
print("Số cạnh:", G.number_of_edges())

# 3. Chọn node trung tâm
start_node = list(G.nodes())[50]

print("Node trung tâm:", start_node)
print("Out-degree:", G.out_degree(start_node))
print("In-degree :", G.in_degree(start_node))

# 4. Lấy vùng lân cận 2-hop

nodes = nx.single_source_shortest_path_length(
    G,
    start_node,
    cutoff=2
).keys()

subG = G.subgraph(nodes).copy()

print("\n===== SUBGRAPH =====")
print("Số node:", subG.number_of_nodes())
print("Số cạnh:", subG.number_of_edges())


# 5. Tô màu node
colors = []

for node in subG.nodes():

    if node == start_node:
        colors.append("dodgerblue")      # Node trung tâm

    else:
        colors.append("mediumorchid")    # Hàng xóm

# ==========================================
# 6. Tính vị trí node
# ==========================================

pos = nx.spring_layout(
    subG,
    seed=42,
    k=0.5
)

# ==========================================
# 7. Tạo nền đen
# ==========================================

fig = plt.figure(
    figsize=(14, 10),
    facecolor="black"
)

ax = plt.gca()
ax.set_facecolor("black")

# ==========================================
# 8. Vẽ đồ thị có hướng
# ==========================================

nx.draw_networkx_nodes(
    subG,
    pos,
    node_color=colors,
    node_size=180,
    alpha=0.95
)

nx.draw_networkx_edges(
    subG,
    pos,
    edge_color="gray",
    width=1.2,
    alpha=0.8,
    arrows=True,
    arrowsize=15,
    arrowstyle="-|>"
)

# ==========================================
# 9. Tiêu đề
# ==========================================

plt.title(
    f"Directed 2-Hop Neighborhood of Node {start_node}",
    color="white",
    fontsize=16
)

plt.axis("off")

plt.show()