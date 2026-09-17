def intersection(box1, box2, axis=(0, 1)):
    # 计算交集面积
    area = 1
    if 1 in axis:
        x_min = max(box1[0], box2[0])
        x_max = min(box1[2], box2[2])
        area *= max(0, x_max - x_min)
    if 0 in axis:
        y_min = max(box1[1], box2[1])
        y_max = min(box1[3], box2[3])
        area *= max(0, y_max - y_min)
    return area


def union(box1, box2, axis=(0, 1)):
    # 计算并集面积
    area = [1, 1, 1, 1]
    if 1 in axis:
        area[0] = box1[2] - box1[0]
        area[1] = box2[2] - box2[0]
    if 0 in axis:
        area[2] = box1[3] - box1[1]
        area[3] = box2[3] - box2[1]
    area = area[0] * area[2] + area[1] * area[3]
    return area - intersection(box1, box2, axis)


def iou(box1, box2, axis=(0, 1)):
    try:
        # 通过axis计算不同方向iou
        if isinstance(axis, int):
            axis = (axis,)

        assert axis

        # 计算交集
        intersection_area = intersection(box1, box2, axis)

        # 计算并集
        union_area = union(box1, box2, axis)

        # 计算IOU
        iou = intersection_area / union_area

        return iou
    except TypeError:
        return None


if __name__ == "__main__":
    box1 = [264, 3800, 1386, 3832]
    box2 = [251, 3747, 1385, 3885]
    print(iou(box1, box2))
    print(iou(box1, box2, axis=0))
    print(iou(box1, box2, axis=1))
