import tkinter as tk
from PIL import Image, ImageDraw

class DrawingApp:
    def __init__(self, master, size=28, scale=10):
        self.master = master
        self.size = size
        self.scale = scale
        self.width = size * scale
        self.height = size * scale

        self.canvas = tk.Canvas(master, width=self.width, height=self.height, bg="white")
        self.canvas.pack()

        self.image = Image.new("L", (self.width, self.height), color=255)
        self.draw = ImageDraw.Draw(self.image)

        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.paint)

        tk.Button(master, text="Effacer", command=self.clear).pack(side=tk.LEFT)
        tk.Button(master, text="Exporter (28x28)", command=self.export).pack(side=tk.LEFT)

    def paint(self, event):
        r = 8  # rayon du pinceau
        x1, y1 = event.x - r, event.y - r
        x2, y2 = event.x + r, event.y + r
        self.canvas.create_oval(x1, y1, x2, y2, fill="black", outline="black")
        self.draw.ellipse([x1, y1, x2, y2], fill=0)

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, self.width, self.height], fill=255)

    def export(self):
        small_img = self.image.resize((self.size, self.size), Image.LANCZOS)
        small_img.show()  # aperçu rapide
        small_img.save("myDraw/drawing_28x28.png")
        print("✅ Image sauvegardée dans /myDraw")

if __name__ == "__main__":
    root = tk.Tk()
    root.title("Dessin 28x28 - Noir & Blanc")
    app = DrawingApp(root)
    root.mainloop()
