# 📦 **kaveh-ocr**

**kaveh-ocr** is a lightweight, GPU-accelerated OCR pipeline built on top of **Nanonets-OCR2-3B Qwen2.5-VL**, designed for high-quality document understanding, table extraction, LaTeX equation recognition, and intelligent image description.

It offers two clear modes of operation:

* **Non-streaming** → returns the full OCR output (`__call__`)
* **Streaming** → yields partial text chunks as the model generates (`stream()`)

The package also:

* Automatically downloads and caches the model in `./models`
* Loads it on GPU (`cuda`) with FP16 for high speed
* Allows default prompts and per-call prompt overrides
* Works with local image paths

---

## 🔧 Installation

```bash
pip install kaveh-ocr
```

Or install locally:

```bash
pip install -e .
```

---

## 🧠 Quick Start

```python
from kaveh_ocr import KavehOCR

ocr = KavehOCR(
    default_prompt="""
    Extract text naturally.
    Convert tables to HTML and equations to LaTeX.
    Include image descriptions inside <img></img>.
    """
)

result = ocr("document.jpg")  # full output
print(result)
```

---

# 🎛️ Two Modes of Operation

## 1️⃣ Non-streaming (full final result)

Call the instance directly:

```python
result = ocr("page.jpg")
print(result)
```

You can override the prompt:

```python
result = ocr("page.jpg", prompt="Extract plain text only.")
```

---

## 2️⃣ Streaming Mode

To get incremental text as tokens are generated:

```python
for chunk in ocr.stream("page.jpg"):
    print(chunk)
```

Override prompt:

```python
for chunk in ocr.stream("page.jpg", prompt="Extract tables only."):
    print(chunk)
```

---

# 🏗️ Class Reference

### `class KavehOCR`

#### **Constructor**

```python
KavehOCR(
    model_id="nanonets/Nanonets-OCR2-3B",
    model_dir="./models",
    default_prompt=None,
    device="cuda",
    dtype=torch.float16,
)
```

* **model_id** – HuggingFace model repo
* **model_dir** – cache directory for local model files
* **default_prompt** – applied for all calls unless overridden
* **device** – `"cuda"` recommended
* **dtype** – FP16 for speed

---

### **Non-streaming (full result)**

```python
__call__(self, image_path: str, prompt: Optional[str] = None) -> str
```

**Returns:** the complete generated OCR output as a string.

---

### **Streaming**

```python
stream(self, image_path: str, prompt: Optional[str] = None)
```

**Yields:** incremental partial outputs as a generator.

---
