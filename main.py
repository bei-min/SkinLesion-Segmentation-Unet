from common import *
from UNet import UNet
from ISICDataset import ISICDataset
# 定义超参数
# 2594张
IMAGE_path = r"E:\DeepLearning\notebook\isic2018\ISIC2018_Task1-2_Training_Input"
MASK_path = r"E:\DeepLearning\notebook\isic2018\ISIC2018_Task1_Training_GroundTruth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 2
size = 112
learning_rate = 0.001
num_epochs = 2

# 创建模型开始训练
model = UNet(n_channels = 3 , n_classes = 2)
model.to(device)

MODEL_PATH = "best.pth"
if os.path.exists(MODEL_PATH):
    print(f"检测到已有模型文件 {MODEL_PATH}，跳过训练，直接加载模型...")
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
        print("模型加载完成！")
    except Exception as e:
        print(f"模型加载失败：{e}，将重新训练...")
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
else:
    print(f"未检测到模型文件 {MODEL_PATH}，开始训练...")

    # 数据增强
    tranform = A.Compose([
        A.Resize(height=size, width=size),
        A.Rotate(limit=35, p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),

    ])

    test_tranform = A.Compose([
        A.Resize(height=size, width=size),
    ])

    # 获取图片列表
    all_ids = [image_file[:-4] for image_file in os.listdir(IMAGE_path) if image_file.endswith("jpg") ]
    np.random.shuffle(all_ids)

    # 训练验证 8 ：2
    split_ids = int(0.8 * len(all_ids))

    # 获取
    train_ids = all_ids[:split_ids]
    test_ids = all_ids[split_ids:]

    # print(len(train_ids))
    # print(len(test_ids))

    # 创建数据集
    train_dataset = ISICDataset(img_path = IMAGE_path ,
               mask_path = MASK_path ,
               size = size ,
               tranform = tranform ,
               ids = train_ids)
    test_dataset = ISICDataset(img_path = IMAGE_path ,
               mask_path = MASK_path ,
               size = size ,
               tranform = test_tranform ,
               ids = test_ids)

    # print(train_dataset[0])

    # 创建 DataLoader
    train_loader = DataLoader(train_dataset , batch_size = batch_size , shuffle = True)
    test_loader = DataLoader(test_dataset , batch_size = batch_size , shuffle = False)

    # 创建损失函数
    criterion = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters() , lr = learning_rate)

    best_dice = 0

    for epoch in range(num_epochs):
        print("轮数 : ", epoch + 1)
        # 训练阶段
        model.train()

        loop = tqdm(enumerate(train_loader), total=len(train_loader))

        train_loss = 0.0
        for batch_idx, (images, masks) in loop:
            # 把图像和标签放 coda 上
            images, masks = images.to(device), masks.to(device)

            # 梯度清零
            opt.zero_grad()

            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, masks)

            # 反向传播
            loss.backward()
            opt.step()

            # 记录一下 loss
            train_loss += loss.item()
            loop.set_description(f"Epoch[{epoch + 1}/{num_epochs}] , Loss : [{loss : .4f}]")

        avg_train_loss = train_loss / len(train_loader)

        # 验证
        model.eval()
        dice_score = 0
        with torch.no_grad():
            for images, masks in test_loader:
                images = images.to(device)
                masks = masks.to(device)
                # 前向传播
                outputs = model(images)
                preds = torch.softmax(outputs, dim=1)

                preds = torch.argmax(preds, dim=1)
                # 计算 dice
                dice = (2 * (preds * masks).sum()) / ((preds + masks).sum() + 1e-8)
                dice_score += dice.item()
            # 平均 dice_score
            avg_dice = dice_score / len(test_loader)

            print(f"Epoch{epoch + 1} / {num_epochs}")
            print(f"avc_train_loss: {avg_train_loss : .4f}")
            print(f"Test avg_dice: {avg_dice : .4f}")

            # 保存最好的模型
            if avg_dice > best_dice:
                best_dice = avg_dice
                torch.save(model.state_dict(), "best.pth")
                print(f"Best dice : {best_dice: .4f}")

            print("-" * 50)

