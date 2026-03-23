from common import *

## 自定义数据集
class ISICDataset(Dataset):
    def __init__(self, img_path, mask_path, size, tranform=None, ids=None):
        self.img_path = img_path
        self.mask_path = mask_path
        self.size = size
        self.tranform = tranform

        if ids is None:
            [image_file[:-4] for image_file in os.listdir(img_path) if image_file.endswith(".jpg")]
        else:
            self.ids = ids

    def __getitem__(self, idx):
        image_path = os.path.join(self.img_path, self.ids[idx] + ".jpg")
        mask_path = os.path.join(self.mask_path, self.ids[idx] + "_segmentation.png")

        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # print(img)
        # print(mask)

        # BGR -> RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ret, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        # 做数据增强
        if self.tranform:
            augmentation = self.tranform(image=img, mask=mask)
            img = augmentation['image']
            mask = augmentation['mask']

        # b , h , w , c -> b , c , h , w
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255
        mask = torch.from_numpy(mask).long()

        mask[mask == 255] = 1

        return img, mask

    def __len__(self):
        return len(self.ids)