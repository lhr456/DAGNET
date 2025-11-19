import torch
import torch.nn as nn
from collections import deque


class Node(nn.Module):  # 改为继承nn.Module
    def __init__(self, name, input_dim, output_dim, compute_func=None):
        super().__init__()  # 调用父类初始化
        self.name = name
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.compute_func = compute_func
        self.children = []
        self.parents = []
        self.value = None

        # 使用nn.Parameter来确保参数需要梯度
        self.mlp = nn.Linear(input_dim, output_dim)

    def add_child(self, child_node):
        self.children.append(child_node)
        child_node.parents.append(self)

    def set_value(self, value):
        # 确保值的梯度信息被保留
        if value is not None and torch.is_tensor(value):
            # 如果输入值需要梯度，确保当前值也保持梯度
            if value.requires_grad:
                self.value = value
            else:
                self.value = value.detach()
        else:
            self.value = value

    def compute(self, inputs):
        if self.compute_func:
            result = self.compute_func(inputs)
            # 确保自定义函数的输出需要梯度
            if torch.is_tensor(result) and not result.requires_grad:
                result = result.clone().requires_grad_(True)
            return result
        else:
            return self.mlp(inputs)


class DAG(nn.Module):
    def __init__(self):
        super().__init__()
        self.nodes = nn.ModuleDict()  # 使用ModuleDict来正确注册子模块
        self.input_nodes = []
        self.output_nodes = []

    def add_node(self, node):
        self.nodes[node.name] = node

    def add_edge(self, parent_name, child_name):
        parent_node = self.nodes[parent_name]
        child_node = self.nodes[child_name]
        parent_node.add_child(child_node)

    def set_input(self, input_node):
        self.input_nodes.append(input_node)

    def set_output(self, output_node):
        self.output_nodes.append(output_node)

    def forward(self, inputs):
        # 设置输入节点的值，确保输入张量需要梯度
        for input_node in self.input_nodes:
            if input_node.name in inputs:
                input_value = inputs[input_node.name]
                # 确保输入张量需要梯度以进行反向传播
                if torch.is_tensor(input_value) and not input_value.requires_grad:
                    input_value = input_value.clone().requires_grad_(True)
                input_node.set_value(input_value)

        # 拓扑排序确保正确的计算顺序
        sorted_nodes = self.topological_sort()

        # 按顺序计算每个节点的值
        for node in sorted_nodes:
            if node not in self.input_nodes:
                # 收集父节点的值
                parent_values = [parent.value for parent in node.parents
                                 if parent.value is not None]

                if parent_values:
                    # 检查所有父节点值是否都有梯度信息
                    requires_grad = any(p.requires_grad for p in parent_values
                                        if torch.is_tensor(p))

                    # 合并父节点输出
                    combined_input = torch.cat(parent_values, dim=1)

                    # 如果任何父节点需要梯度，确保合并后的输入也需要
                    if requires_grad and not combined_input.requires_grad:
                        combined_input = combined_input.clone().requires_grad_(True)

                    # 计算节点值
                    node_value = node.compute(combined_input)

                    # 确保节点值有梯度信息
                    if torch.is_tensor(node_value) and requires_grad and not node_value.requires_grad:
                        node_value = node_value.clone().requires_grad_(True)

                    node.set_value(node_value)

        # 返回输出节点的值
        output_values = {}
        for node in self.output_nodes:
            if node.value is not None:
                output_values[node.name] = node.value
            else:
                # 创建零张量占位符，但需要梯度
                output_values[node.name] = torch.zeros(1, 1, requires_grad=True)

        return output_values

    def topological_sort(self):
        # 原有的拓扑排序实现保持不变
        sorted_nodes = []
        in_degree = {node: 0 for node in self.nodes.values()}

        for node in self.nodes.values():
            for child in node.children:
                in_degree[child] += 1

        queue = deque([node for node in self.nodes.values() if in_degree[node] == 0])

        while queue:
            node = queue.popleft()
            sorted_nodes.append(node)

            for child in node.children:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)

        if len(sorted_nodes) != len(self.nodes):
            raise ValueError("DAG contains a cycle")

        return sorted_nodes


# 修改自定义计算函数，确保梯度传播
def custom_compute_func(inputs):
    # 确保操作在计算图内
    result = inputs + 5
    result = torch.relu(result)
    return result

