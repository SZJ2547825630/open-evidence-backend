from collections import deque


class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


def level_list_to_tree(data):
    """由层序数组构建二叉树，例如 [5,1,4,None,None,3,6]"""
    if not data or data[0] is None:
        return None

    root = TreeNode(data[0])
    q = deque([root])
    i = 1

    while q and i < len(data):
        node = q.popleft()

        if i < len(data):
            lv = data[i]
            i += 1
            if lv is not None:
                node.left = TreeNode(lv)
                q.append(node.left)

        if i < len(data):
            rv = data[i]
            i += 1
            if rv is not None:
                node.right = TreeNode(rv)
                q.append(node.right)

    return root


def dp_valid(root):
    if not root:
        return True
    # 你给的原实现逻辑（只检查父子节点）
    if root.left:
        if root.left.val > root.val:
            return False
    elif root.right:
        if root.right.val < root.val:
            return False
    return dp_valid(root.left) and dp_valid(root.right)


def isValidBST(root):
    return dp_valid(root)


def run_demo():
    # 题目里的 null，在 Python 里用 None
    case = [5, 1, 4, None, None, 3, 6]
    root = level_list_to_tree(case)

    print("case =", case)
    print("isValidBST ->", isValidBST(root), "(expected: False)")


if __name__ == "__main__":
    run_demo()

