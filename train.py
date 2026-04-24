import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import os

# 1. สร้าง Dataset Class เอง เพื่อระบุ Path และ Class ให้ชัวร์ที่สุด
class CIFAKEDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []

        # ระบุ Path ตรงๆ ไปที่ FAKE และ REAL
        fake_path = os.path.join(root_dir, 'FAKE')
        real_path = os.path.join(root_dir, 'REAL')

        # ดึงไฟล์จาก FAKE (ให้เป็น Class 0)
        for img_name in os.listdir(fake_path):
            self.images.append(os.path.join(fake_path, img_name))
            self.labels.append(0) # AI

        # ดึงไฟล์จาก REAL (ให้เป็น Class 1)
        for img_name in os.listdir(real_path):
            self.images.append(os.path.join(real_path, img_name))
            self.labels.append(1) # REAL

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.open(self.images[idx]).convert('RGB')
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

# ฟังก์ชันหลักสำหรับการเทรน (ต้องครอบ if __name__ == '__main__':)
def train():
    # 1. การเตรียมรูปภาพ
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 2. โหลดข้อมูล (ระบุ Path เข้าไปที่โฟลเดอร์แม่ของ FAKE/REAL)
    print("--- กำลังเตรียมข้อมูลจาก Path โดยตรง ---")
    train_dataset = CIFAKEDataset('./dataset/train', transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4)

    print(f"จำนวนภาพใน Training Set: {len(train_dataset)} ภาพ")

    # 3. สร้างโมเดล ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to('cuda')

    # 4. ตั้งค่าการเทรน
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    # 5. เริ่มลูปการเทรน
    print("\n--- เริ่มการเทรนบน RTX 3090 (ล็อก 0=AI, 1=จริง) ---")
    epochs = 5 # ลองเทรน 5 รอบก่อนเพื่อเช็คผล
    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        
        for images, labels in train_loader:
            images, labels = images.to('cuda'), labels.to('cuda')
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            running_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} | Acc: {100.*correct/total:.2f}% | Loss: {running_loss/len(train_loader):.4f}")

    # 6. บันทึกผลลัพธ์
    torch.save(model.state_dict(), 'ai_detector_v4.pth')
    print("\n[สำเร็จ] ดาวน์โหลดไฟล์ ai_detector_v4.pth ลงคอมได้เลยครับ!")

# --- จุดสำคัญ: ต้องมีบรรทัดนี้เพื่อแก้ปัญหา RuntimeError ---
if __name__ == '__main__':
    train()