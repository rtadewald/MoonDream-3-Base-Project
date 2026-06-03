from transformers import AutoModelForCausalLM
from PIL import Image
import PIL.ImageDraw
import torch

# Load the model
model = AutoModelForCausalLM.from_pretrained(
    "moondream/moondream3-preview",
    trust_remote_code=True,
    dtype=torch.bfloat16,
    device_map="mps" # or "cuda"
    # device_map={"": "cuda"},

)
model.compile()


# Load your image

image = Image.open("assets/img1.jpeg")


# Query
result = model.query(image=image, question="What's in this image?")
print(result["answer"])



# Points
result = model.point(image, "dark shadow on the neck")
result = model.point(image, "butt curvature")
result = model.point(image, "hair top head")

# Points are normalized coordinates (0-1)
for i, point in enumerate(result["points"]):
    print(f"Point {i+1}: x={point['x']:.3f}, y={point['y']:.3f}")


# Make a copy to draw on if desired
image_with_dots = image.copy()
draw = PIL.ImageDraw.Draw(image_with_dots)

w, h = image_with_dots.size
radius = max(3, int(0.01 * min(w, h)))

for point in result["points"]:
    x = int(point['x'] * w)
    y = int(point['y'] * h)
    draw.ellipse(
        (x-radius, y-radius, x+radius, y+radius),
        fill=(255, 0, 0),
        outline=None
    )
image_with_dots



# Optionally set sampling settings
settings = {"temperature": 0.5, "max_tokens": 768, "top_p": 0.3}

# Generate a short caption
short_result = model.caption(
    image, 
    length="short", 
    settings=settings
)
print(short_result)



# Detect objects
result = model.detect(image, "hair top head")

# Bounding boxes are normalized coordinates (0-1)
for i, obj in enumerate(result["objects"]):
    print(f"Object {i+1}: "
          f"x_min={obj['x_min']:.3f}, y_min={obj['y_min']:.3f}, "
          f"x_max={obj['x_max']:.3f}, y_max={obj['y_max']:.3f}")

# Make a copy to draw bounding boxes
image_with_boxes = image.copy()
draw = PIL.ImageDraw.Draw(image_with_boxes)
w, h = image_with_boxes.size

for obj in result["objects"]:
    x_min = int(obj['x_min'] * w)
    y_min = int(obj['y_min'] * h)
    x_max = int(obj['x_max'] * w)
    y_max = int(obj['y_max'] * h)
    draw.rectangle(
        [(x_min, y_min), (x_max, y_max)],
        outline=(0, 255, 0),
        width=3
    )

image_with_boxes



# Encode image once
encoded = model.encode_image(image)

questions = [
    "How many people are in this image?",
    "What time of day was this taken?",
    "What's the weather like?"
]

for q in questions:
    result = model.query(image=encoded, question=q, reasoning=False)
    print(f"Q: {q}")
    print(f"A: {result['answer']}\n")

caption = model.caption(encoded, length="normal")
objects = model.detect(encoded, "vehicle")



# Control maximum number of objects
settings = {"max_objects": 10}
result = model.detect(image, "person", settings=settings)