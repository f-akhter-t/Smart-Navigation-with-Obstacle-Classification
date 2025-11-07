import cv2
import urllib.request
import numpy as np


url = 'http://172.20.10.2/cam-mid.jpg'


CONFIG_PATH = 'C:/yolo/yolov4.cfg'  
WEIGHTS_PATH = 'C:/yolo/yolov4.weights' 
LABELS_PATH = 'C:/yolo/coco.names' 


net = cv2.dnn.readNet(WEIGHTS_PATH, CONFIG_PATH)


with open(LABELS_PATH, 'r') as f:
    labels = [line.strip() for line in f.readlines()]

layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]


def fetch_frame():
    try:
        img_resp = urllib.request.urlopen(url)
        imgnp = np.array(bytearray(img_resp.read()), dtype=np.uint8)
        return cv2.imdecode(imgnp, -1)
    except Exception as e:
        print(f"Error fetching frame: {e}")
        return None

def run1():
    cv2.namedWindow("detection", cv2.WINDOW_AUTOSIZE)
    while True:
        frame = fetch_frame()
        if frame is None:
            continue

        
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (320, 320), (0, 0, 0), True, crop=False)
        net.setInput(blob)
        outs = net.forward(output_layers)

        
        class_ids, confidences, boxes = [], [], []
        height, width, _ = frame.shape

        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if confidence > 0.6:
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.3, 0.4)
        for i in range(len(boxes)):
            if i in indexes:
                x, y, w, h = boxes[i]
                label = str(labels[class_ids[i]])
                confidence = confidences[i]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {confidence:.2f}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

       
        cv2.imshow('detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

if __name__ == '__main__':
    print("Started detection")
    run1() 
