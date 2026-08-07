import pytesseract
import cv2

# (Optional but safe) set path if needed
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

img = cv2.imread("image.png")

text = pytesseract.image_to_string(img)
print(text)