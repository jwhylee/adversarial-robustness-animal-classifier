import torch
from PIL import Image
from torchvision.transforms import v2
from model import CNN


CLASSES = ["cane", "cavallo", "elefante", "farfalla", "gallina",
           "gatto", "mucca", "pecora", "ragno", "scoiattolo"]
KR = {
    "cane": "개", "cavallo": "말", "elefante": "코끼리", "farfalla": "나비",
    "gallina": "닭", "gatto": "고양이", "mucca": "소", "pecora": "양",
    "ragno": "거미", "scoiattolo": "다람쥐",
}

device = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")

model = CNN().to(device)
model.load_state_dict(torch.load("cnn_base.pth", map_location=device))
model.eval()

transform = v2.Compose([
    v2.ToImage(),
    v2.RGB(),
    v2.Resize((64, 64)),
    v2.ToDtype(torch.float32, scale=True),
])


img_path = "/Users/jylee/JYLee/CS/project/svd_purification/sample_picture/cow.jpg"
img = Image.open(img_path).convert("RGB")
x = transform(img).unsqueeze(0).to(device)

with torch.no_grad():
    probs = torch.softmax(model(x), dim=1)[0]

top3 = torch.topk(probs, 3)
print(f"{img_path}")
for p, i in zip(top3.values, top3.indices):
    name = CLASSES[i]
    print(f"{KR[name]}: {p:.1%}")
