
from imutils.perspective import four_point_transform
from imutils import contours
import numpy as np
import imutils
import cv2

IMAGE_PATH = "images/image3.png"   # <-- sửa lại nếu file ở chỗ khác

ANSWER_KEY = {
    0: 1,  # Q1 -> B
    1: 4,  # Q2 -> E
    2: 0,  # Q3 -> A
    3: 3,  # Q4 -> D
    4: 1   # Q5 -> B
}
ROWS = len(ANSWER_KEY)
CHOICES_PER_Q = 5

# ---------------------------------------------------
# 3. Đọc ảnh + Canny
# ---------------------------------------------------
image = cv2.imread(IMAGE_PATH)
if image is None:
    raise FileNotFoundError(f"Không đọc được ảnh: {IMAGE_PATH}")

gray    = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
edged   = cv2.Canny(blurred, 75, 200)


# 4. Tìm tờ giấy. Nếu không tìm được 4 góc thì fallback
cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE)
cnts = imutils.grab_contours(cnts)
docCnt = None

if len(cnts) > 0:
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    for c in cnts:
        peri   = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            docCnt = approx
            break

if docCnt is not None:
    print("[INFO] Tìm được 4 góc, dùng four_point_transform.")
    paper  = four_point_transform(image, docCnt.reshape(4, 2))
    warped = four_point_transform(gray,  docCnt.reshape(4, 2))
else:
    print("[WARN] Không tìm được 4 góc, dùng luôn toàn bộ ảnh gốc.")
    paper  = image.copy()
    warped = gray.copy()

# chuẩn hóa kích thước cho ổn định
TARGET_W, TARGET_H = 800, 1200
paper  = cv2.resize(paper,  (TARGET_W, TARGET_H))
warped = cv2.resize(warped, (TARGET_W, TARGET_H))


# 5. Threshold Otsu
thresh = cv2.threshold(
    warped, 0, 255,
    cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
)[1]


# 6. Tìm contour của các ô tròn (bubble)
cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE)
cnts = imutils.grab_contours(cnts)

questionCnts = []
for c in cnts:
    (x, y, w, h) = cv2.boundingRect(c)
    cx = x + w / 2.0
    ar = w / float(h)

    # bỏ 3 lỗ giấy bên trái (tâm nằm quá gần mép trái)
    if cx < 0.18 * TARGET_W:
        continue

    # bỏ contour quá nhỏ (nhiễu)
    if w < 20 or h < 20:
        continue

    # hình tương đối tròn/vuông
    if ar < 0.8 or ar > 1.2:
        continue

    questionCnts.append(c)

print("[INFO] Số bubble tìm được:", len(questionCnts))

if len(questionCnts) == 0:
    dbg = cv2.resize(thresh, None, fx=0.6, fy=0.6)
    cv2.imshow("Thresh debug", dbg)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    raise RuntimeError("Không bắt được ô nào – cần xem lại threshold hoặc filter.")


# 7. Sắp xếp bubble theo hàng/cột
questionCnts = contours.sort_contours(
    questionCnts, method="top-to-bottom"
)[0]

expected = ROWS * CHOICES_PER_Q
print(f"[INFO] Mong đợi {expected} ô, hiện thấy {len(questionCnts)} ô")

if len(questionCnts) < expected:
    print("[WARN] Số ô ít hơn mong đợi, một vài câu cuối có thể bị bỏ qua.")

# Ngưỡng để quyết định câu có tô hay không
MIN_ABS_PIXELS = 1200   # ngưỡng tuyệt đối (có thể chỉnh)
MIN_RATIO      = 1.2

correct = 0

for (q, i) in enumerate(np.arange(0, len(questionCnts), CHOICES_PER_Q)):
    cnts_row = contours.sort_contours(
        questionCnts[i:i + CHOICES_PER_Q]
    )[0]

    if len(cnts_row) != CHOICES_PER_Q:
        print(f"[WARN] Câu {q+1} chỉ thấy {len(cnts_row)} ô, bỏ qua.")
        continue

    # ---- tính tổng pixel cho từng ô trong câu q ----
    totals = []
    for (j, c) in enumerate(cnts_row):
        mask = np.zeros(thresh.shape, dtype="uint8")
        cv2.drawContours(mask, [c], -1, 255, -1)

        masked = cv2.bitwise_and(thresh, thresh, mask=mask)
        total  = cv2.countNonZero(masked)
        totals.append((total, j, c))

    # sắp theo total tăng dần
    totals_sorted = sorted(totals, key=lambda t: t[0])
    max_total, max_idx, max_contour = totals_sorted[-1]
    second_total = totals_sorted[-2][0] if len(totals_sorted) > 1 else 0

    # ---- quyết định câu này có được coi là "đã tô" hay chưa ----
    answered = (max_total > MIN_ABS_PIXELS) and (max_total > second_total * MIN_RATIO)

    # Đáp án đúng
    k = ANSWER_KEY.get(q, None)
    if k is None:
        continue

    if not answered:
        continue

    # Nếu hợp lệ → khoanh xanh nếu đúng, đỏ nếu sai
    color = (0, 0, 255)
    if k == max_idx:
        color = (0, 255, 0)
        correct += 1

    cv2.drawContours(paper, [cnts_row[k]], -1, color, 3)

    # vẽ contour đáp án đúng
    cv2.drawContours(paper, [cnts_row[k]], -1, color, 3)


# 8. Tính điểm & hiển thị
score = (correct / float(ROWS)) * 100.0
print("[INFO] score: {:.2f}%".format(score))

cv2.putText(paper, "{:.2f}%".format(score), (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

SCALE = 0.5
orig_disp = cv2.resize(image, None, fx=SCALE, fy=SCALE)
exam_disp = cv2.resize(paper, None, fx=SCALE, fy=SCALE)

cv2.imshow("Original", orig_disp)
cv2.imshow("Exam", exam_disp)
cv2.waitKey(0)
cv2.destroyAllWindows()
