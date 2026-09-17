# %%
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

load_from = "/vepfs/fs_uniaims/em/poc/ys/0619/img"
save_to = (
    "/vepfs/fs_users/haoyitao/projects/02_SEM/dataset/scalebar_recognization/background"
)

idx = 0
files = sorted(os.listdir(load_from))[:30]
for f in files:
    cond = f.rsplit(".", 1)[0] + ".json" not in files
    cond = "2023" in f.lower()
    if True:
        bgr_image = cv2.imread(os.path.join(load_from, f))
        image = cv2.imread(os.path.join(load_from, f), 0)
        if image is None:
            continue

        print(f)

        h, w = image.shape[0], image.shape[1]

        hist = np.median(image, axis=1)
        hist[hist > 245] = 0  # horizontal line
        hist[-5:] = hist[-10:-5].mean()  # bottom line

        mark = hist[-20:].mean()
        offset = 2
        try:
            y0 = (
                int(
                    np.argmax(
                        np.nonzero(
                            ~np.logical_and(hist > mark - offset, hist < mark + offset)
                        )
                    )
                )
                - 1
            )
            print(y0, mark, offset)
        except Exception as E:

            print(hist)
            raise E

        # y0 = int(0.8 * h)

        # plt.imshow(image, cmap"gray")
        # plt.show()

        # plt.scatter(range(hist.shape[0]), hist)
        # plt.show()

        plt.figure(figsize=(3, 3))
        plt.imshow(bgr_image[:y0], cmap="gray")
        plt.show()
        # break

        while os.path.exists(os.path.join(save_to, f"{idx:05d}.png")):
            idx += 1

        print("save to ", os.path.join(save_to, f"{idx:05d}.png"))
        cv2.imwrite(os.path.join(save_to, f"{idx:05d}.png"), bgr_image[:y0])
        # break
