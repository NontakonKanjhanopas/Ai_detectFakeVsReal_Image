import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog

class AIDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ระบบตรวจภาพ AI - วิศวะคอม PSU")
        self.root.geometry("500x650")
        self.root.configure(bg="#2c3e50")

        # โหลดโมเดล (รันบน CPU เครื่องตัวเอง)
        self.model = models.resnet18()
        self.model.fc = nn.Linear(self.model.fc.in_features, 2)
        # แก้บรรทัดที่มีปัญหาเป็นแบบนี้
        self.model.load_state_dict(torch.load('ai_detector_v4.pth', map_location='cpu', weights_only=False))
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((32, 32)),   
            transforms.Resize((224, 224)), 
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        self.setup_ui()

    def setup_ui(self):
        tk.Label(self.root, text="AI Image Detector", fg="white", bg="#2c3e50", font=("Arial", 20, "bold")).pack(pady=20)
        self.canvas = tk.Canvas(self.root, width=300, height=300, bg="white")
        self.canvas.pack()
        tk.Button(self.root, text="เลือกรูปภาพ", command=self.predict, bg="#3498db", fg="white", pady=10).pack(pady=30)
        self.label_res = tk.Label(self.root, text="รอตรวจสอบ...", bg="#2c3e50", fg="white", font=("Arial", 16))
        self.label_res.pack()

    def predict(self):
        path = filedialog.askopenfilename()
        if not path: return
        
        img = Image.open(path).convert('RGB')
        img_disp = img.resize((300, 300))
        self.photo = ImageTk.PhotoImage(img_disp)
        self.canvas.create_image(150, 150, image=self.photo)

        img_t = self.transform(img).unsqueeze(0)
        with torch.no_grad():
            out = self.model(img_t)
            prob = torch.nn.functional.softmax(out, dim=1)
            conf, pred = torch.max(prob, 1)

        # 0=FAKE (AI), 1=REAL (จริง)
        res = "AI GENERATED (FAKE)" if pred.item() == 0 else "REAL IMAGE (AUTHENTIC)"
        color = "#e74c3c" if pred.item() == 0 else "#2ecc71"
        self.label_res.config(text=f"{res}\nมั่นใจ: {conf.item()*100:.2f}%", fg=color)

if __name__ == "__main__":
    root = tk.Tk()
    AIDetectorApp(root)
    root.mainloop()