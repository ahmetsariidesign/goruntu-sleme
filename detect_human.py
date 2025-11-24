import cv2

def main():
    # Kamerayı aç (0 = ilk kamera)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Kamera açılamadı. Başka bir uygulama kamera kullanıyor olabilir veya kameranız bağlı değil.")
        return

    # HOG insan dedektörü (OpenCV'nin ön-eğitimli SVM detector)
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    # Yüz için Haar cascade (OpenCV içinde gelen xml path'lerinden biri)
    # Eğer sistemde farklı bir path gerekirse, OpenCV paketindeki xml dosyasını belirtmeniz gerekir.
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Küçültme (hızı artırır)
        orig = frame.copy()
        frame_resized = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))

        # İnsan (tam vücut) tespiti: HOG
        boxes, weights = hog.detectMultiScale(frame_resized, winStride=(8,8), padding=(8,8), scale=1.05)

        human_detected = False
        # HOG tarafından tespit edilen kutuları çiz
        for (x, y, w, h) in boxes:
            # Küçültülmüş koordinatları orijinale ölçekle
            scale_x = orig.shape[1] / frame_resized.shape[1]
            scale_y = orig.shape[0] / frame_resized.shape[0]
            rx, ry, rw, rh = int(x * scale_x), int(y * scale_y), int(w * scale_x), int(h * scale_y)
            cv2.rectangle(orig, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)
            human_detected = True

        # Yüz tespiti (insan olup olmadığının daha güçlü bir göstergesi)
        gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))
        for (x, y, w, h) in faces:
            scale_x = orig.shape[1] / frame_resized.shape[1]
            scale_y = orig.shape[0] / frame_resized.shape[0]
            rx, ry, rw, rh = int(x * scale_x), int(y * scale_y), int(w * scale_x), int(h * scale_y)
            cv2.rectangle(orig, (rx, ry), (rx + rw, ry + rh), (255, 0, 0), 2)
            human_detected = True

        # Etiket
        label = "Human" if human_detected else "Not human"
        # Arka planlı etiket kutusu
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(orig, (10, 10), (10 + text_w + 10, 10 + text_h + 10), (0,0,0), -1)
        cv2.putText(orig, label, (15, 10 + text_h), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

        cv2.imshow("Human Detector (press 'q' to quit)", orig)

        # 'q' ile çık
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
