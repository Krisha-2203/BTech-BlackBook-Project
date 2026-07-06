from django.shortcuts import render,HttpResponseRedirect
from scipy.spatial import distance
from imutils import face_utils
import tensorflow as tf
import imutils
import dlib
import cv2
import os
import re
import numpy as np
from tqdm import tqdm_notebook 
from os.path import isfile, join
import tkinter as tk
from tkinter import filedialog
from tkinter import *
from PIL import ImageTk, Image
import numpy 
import glob
import os
import argparse
import cv2
import pandas as pd
from skimage import io




def homeView(request):
    return render(request,'driver_distraction/index.html')

def eyeDetection(request):
    def eye_aspect_ratio(eye):
        A = distance.euclidean(eye[1], eye[5])
        B = distance.euclidean(eye[2], eye[4])
        C = distance.euclidean(eye[0], eye[3])
        ear = (A + B) / (2.0 * C)
        return ear
        
    thresh = 0.25
    frame_check = 20
    detect = dlib.get_frontal_face_detector()
    predict = dlib.shape_predictor("./static/eyeDetection/models/shape_predictor_68_face_landmarks.dat")# Dat file is the crux of the code

    (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
    (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]
    cap=cv2.VideoCapture(0)
    flag=0
    while True:
        ret, frame=cap.read()
        frame = imutils.resize(frame, width=650)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        subjects = detect(gray, 0)
        for subject in subjects:
            shape = predict(gray, subject)
            shape = face_utils.shape_to_np(shape)#converting to NumPy Array
            leftEye = shape[lStart:lEnd]
            rightEye = shape[rStart:rEnd]
            leftEAR = eye_aspect_ratio(leftEye)
            rightEAR = eye_aspect_ratio(rightEye)
            ear = (leftEAR + rightEAR) / 2.0
            leftEyeHull = cv2.convexHull(leftEye)
            rightEyeHull = cv2.convexHull(rightEye)
            cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)
            if ear < thresh:
                flag += 1
                print (flag)
                if flag >= frame_check:
                    cv2.putText(frame, "************************ALERT!***************************", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.putText(frame, "************************ALERT!***************************", (10,475),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    #print ("Drowsy")
            else:
                flag = 0
            
        cv2.putText(frame,"To Quit press 'q' or 'Esc'",(10,450),cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Drowsiness Detectiom", frame)
        # Wait for Esc key or "q" to stop
        key = cv2.waitKey(1) & 0xFF
        if cv2.waitKey(33) == 27 or key == ord("q"):
            break
    cv2.destroyAllWindows()
    cap.release()
    return HttpResponseRedirect('/')

def laneDetection(request):
    file_name = 'lane_detection_video'

    # Read the video from specified path
    cam = cv2.VideoCapture('./static/laneDetection/' + file_name+".mp4")

    try:
        # creating a folder to store frames
        if not os.path.exists('./static/laneDetection/' + file_name):
            os.makedirs('./static/laneDetection/' + file_name)
            
    # if not created then raise error
    except OSError:
        print('Error: Creating a folder to store frames')
        
    #frame
    currentframe = 0

    while(True):
        #reading from frame
        ret, frame = cam.read()
        
        if ret:
            #if video is still left continue creating images
            name = './static/laneDetection/' + file_name + '/frame' + str(currentframe) + '.jpg'
            print('Creating...' + name)
            
            #writing the extracted images
            cv2.imwrite(name,frame)
            
            currentframe += 1
        else:
            break
            
    #Release all space and windows once done
    cam.release()
    cv2.destroyAllWindows()

    # get the list of all the frames in the specified directory
    col_frames = os.listdir('./static/laneDetection/' + file_name + '/')
    col_frames.sort(key=lambda f: int(re.sub('\D', '', f)))

    # load frames
    col_images=[]
    for i in tqdm_notebook(col_frames):
        img = cv2.imread('./static/laneDetection/' + file_name + '/' + i)
        col_images.append(img)

    cnt = 0

    for img in tqdm_notebook(col_images):
        
        #getting height and width of single frame
        height, width = img[:,:,0].shape

        # create a zero array
        stencil = np.zeros_like(img[:,:,0])

        # specify coordinates of the polygon
        polygon = np.array([[width*0.17,height], [width*0.45,height*0.60], [width*0.76,height*0.60], [width,height]], 'int32')

        # fill polygon with ones
        cv2.fillConvexPoly(stencil, polygon, 1)
        
        # apply frame mask
        masked = cv2.bitwise_and(img[:,:,0], img[:,:,0], mask=stencil)
        
        # apply image thresholding
        ret, thresh = cv2.threshold(masked, 130, 145, cv2.THRESH_BINARY)

        # apply Hough Line Transformation
        lines = cv2.HoughLinesP(thresh, 1, np.pi/180, 30, maxLineGap=200)
        dmy = img.copy()
        
        # Plot detected lines
        try:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(dmy, (x1, y1), (x2, y2), (255, 0, 0), 3)
        
            try:
                # creating a folder to store the frames with detected lane
                if not os.path.exists('./static/laneDetection/' + file_name + '_detected'):
                    os.makedirs('./static/laneDetection/' + file_name + '_detected')
                
            # if not created then raise error
            except OSError:
                print('Error: Creating a folder to store the frames with detected lane')
            
            cv2.imwrite('./static/laneDetection/' + file_name + '_detected/' + str(cnt) + '.png', dmy)
        
        except TypeError: 
            cv2.imwrite('./static/laneDetection/' + file_name + '_detected/' + str(cnt) + '.png', img)

        cnt+= 1

    # input frames path
    pathIn= './static/laneDetection/' + file_name + '_detected/'

    # output path to save the video
    pathOut = './static/laneDetection/' + file_name + '_output.mp4'

    # specify frames per second
    fps = 30.0


    # get file names of the frames
    files = [f for f in os.listdir(pathIn) if isfile(join(pathIn, f))]
    files.sort(key=lambda f: int(re.sub('\D', '', f)))

    frame_list = []

    for i in tqdm_notebook(range(len(files))):
        file_name=pathIn + files[i]
        #reading each files
        img = cv2.imread(file_name)
        height, width, layers = img.shape
        size = (width,height)
        
        #inserting the frames into an image array
        frame_list.append(img)

    # write the video
    out = cv2.VideoWriter(pathOut,cv2.VideoWriter_fourcc(*'DIVX'), fps, size)

    for i in range(len(frame_list)):
        # writing to a image array
        out.write(frame_list[i])

    out.release()

    # Create a VideoCapture object and read from input file
    cap = cv2.VideoCapture(pathOut)

    # Check if camera opened successfully
    if (cap.isOpened()== False): 
        print("Error opening video  file")
    
    # Read until video is completed
    while(cap.isOpened()):
            
        # Capture frame-by-frame
        ret, frame = cap.read()
        if ret == True:
            
            cv2.putText(frame,"To Quit press 'q' or 'Esc'",(10,30),cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Display the resulting frame
            cv2.imshow('Lane Detection', frame)
        
            # Wait for Esc key or "q" to stop
            key = cv2.waitKey(1) & 0xFF
            if cv2.waitKey(33) == 27 or key == ord("q"):
                break
        
        # Break the loop
        else: 
            break
    
    # When everything done, release 
    # the video capture object
    cap.release()
    
    # Closes all the frames
    cv2.destroyAllWindows()

    return HttpResponseRedirect('/')

def distanceDetection(request):
    def draw_text(img, text,
          font=cv2.FONT_HERSHEY_COMPLEX_SMALL,
          pos=(0, 0),
          font_scale=1,
          font_thickness=1,
          text_color=(255, 255, 255),
          text_color_bg=(0, 0, 0)
          ):
            x, y = pos
            text_size, _ = cv2.getTextSize(text, font, font_scale, font_thickness)
            text_w, text_h = text_size
            cv2.rectangle(img, pos, (x + text_w+2, y + text_h+2), text_color_bg, -1)
            cv2.putText(img, text, (x, y + text_h + font_scale - 1), font, font_scale, text_color, font_thickness)

            return text_size
    def write_predictions_on_frames(df):
        for idx, row in df.iterrows():
            fn = "{}.png".format(int(row['frame']))
            fp = os.path.join(frames_dir, fn)
            x1 = int(row['xmin'])
            y1 = int(row['ymin'])
            x2 = int(row['xmax'])
            y2 = int(row['ymax'])
            if os.path.exists(fp):
                im = cv2.imread(fp)      
                string = "{} meters".format(row['distance'])
                fontface = cv2.FONT_HERSHEY_COMPLEX_SMALL
                draw_text(im, string, fontface,  (x1+3, y1+3))
                cv2.imwrite(fn, im)
                cv2.waitKey(0)
            else:
                print("write_predictions_on_frames: else: ",fp)
    def generate_video_from_frames():
        img_array = []
        imgs = glob.glob(os.path.join(frames_dir, '*.png'))
        size = (360, 640)
        for filename in imgs:
            print("generate_video_from_frames: ",filename)
            img = cv2.imread(filename)
            print(img)
            height, width, layers = img.shape
            size = (width, height)
            #print(int(filename.split('/')[-1].split('.')[0]))
            img_array.append([int((filename.split('/')[-1].split('.')[0]).split('\\')[-1]), img])

            # imgNumber = filename.replace()
            # img_array.append([, img])
        img_array.sort()
        out = cv2.VideoWriter(
            "output.mp4", cv2.VideoWriter_fourcc(*'mp4v'), int(fps), size)
        for i in range(len(img_array)):
            out.write(img_array[i][1])
        out.release()

    def play_video(video_path):
        cap = cv2.VideoCapture(video_path)    
        if not cap.isOpened():
            print("Error: Couldn't open the video file.")
            return    
        while True:
            ret, frame = cap.read()       
            if not ret:
                break       
            cv2.imshow('Video', frame)        
            if cv2.waitKey(int(1000/int(fps))) & 0xFF == ord('q'): # Press 'q' to quit
                break    
        cap.release()
        cv2.destroyAllWindows()
    # argparser = argparse.ArgumentParser(
    # description='visualize data from the dataframe')
    # argparser.add_argument('-d', '--data', help='input data csv file path')
    # argparser.add_argument(
    # '-f', '--frames', help='input annotated video frames path')
    # argparser.add_argument('-fps', help="video frames per second")
    # argparser.add_argument('-r', '--results', help="output directory path")
    # args = argparser.parse_args()

    # # parse arguments
    # #csvfile_path = args.data
    # csvfile_path = "C:/Users/ROG/Downloads/driverDistraction/driverDistraction/static/distanceDetection/data/predictions.csv"
    # #frames_dir = args.frames
    # frames_dir = 'C:\\Users\\ROG\\Downloads\\driverDistraction\\driverDistraction\\static\\distanceDetection\\frames'
    # #fps = args.fps
    fps = "5"
    # #results_dir = args.results=
    # results_dir = "C:/Users/ROG/Downloads/driverDistraction/driverDistraction/static/distanceDetection/final"

    csvfile_path = "./static/distanceDetection/data/predictions.csv"
    frames_dir = "./static/distanceDetection/frames"
    # results_dir = "./static/distanceDetection/final"

    # write predictions on frames
    df = pd.read_csv(csvfile_path)
    # os.chdir(frames_dir)
    write_predictions_on_frames(df)

    # generate video from annotated frames
    # os.chdir(results_dir)
    generate_video_from_frames()

    # Specify the path to your video file
    video_path = './static/distanceDetection/final/output.mp4'

    play_video(video_path)

    return HttpResponseRedirect('/')
 
def trafficSignGuide(request):

    # Load the trained model to classify sign
    from keras.models import load_model
    model = load_model('./static/trafficSignGuide/traffic_classifier.h5')

    # Dictionary to label all traffic signs class
    classes = { 1:'Speed limit (20km/h)',
                2:'Speed limit (30km/h)', 
                3:'Speed limit (50km/h)', 
                4:'Speed limit (60km/h)', 
                5:'Speed limit (70km/h)', 
                6:'Speed limit (80km/h)', 
                7:'End of speed limit (80km/h)', 
                8:'Speed limit (100km/h)', 
                9:'Speed limit (120km/h)', 
                10:'No passing', 
                11:'No passing veh over 3.5 tons', 
                12:'Right-of-way at intersection', 
                13:'Priority road', 
                14:'Yield', 
                15:'Stop', 
                16:'No vehicles', 
                17:'Veh > 3.5 tons prohibited', 
                18:'No entry', 
                19:'General caution', 
                20:'Dangerous curve left', 
                21:'Dangerous curve right', 
                22:'Double curve', 
                23:'Bumpy road', 
                24:'Slippery road', 
                25:'Road narrows on the right', 
                26:'Road work', 
                27:'Traffic signals', 
                28:'Pedestrians', 
                29:'Children crossing', 
                30:'Bicycles crossing', 
                31:'Beware of ice/snow',
                32:'Wild animals crossing', 
                33:'End speed + passing limits', 
                34:'Turn right ahead', 
                35:'Turn left ahead', 
                36:'Ahead only', 
                37:'Go straight or right', 
                38:'Go straight or left', 
                39:'Keep right', 
                40:'Keep left', 
                41:'Roundabout mandatory', 
                42:'End of no passing', 
                43:'End no passing veh > 3.5 tons' }

    # Initialise GUI
    top = tk.Tk()
    top.geometry('800x400')
    top.title('Traffic sign Guide')
    top.configure(background='#191919')
    label = Label(top, background='#191919', font=('consolas',15,'bold'))
    sign_image = Label(top, background='#191919')

    def classify(file_path):
        global label_packed
        image = Image.open(file_path)
        image = image.resize((30,30))
        # #added new
        # img = io.imread(file_path, as_gray=True)[...,None]
        # img = tf.image.resize(img, [32, 32])
        # img = tf.expand_dims(img, axis=0)
        #pred = numpy.argmax(model.predict(img), axis=-1)[0]
        # #added new
        image = numpy.expand_dims(image, axis=0)
        image = numpy.array(image)
        pred = numpy.argmax(model.predict(image), axis=-1)[0] 
        sign = classes[pred+1]
        print(sign)
        label.configure(foreground='#e8e8e8', text=sign) 

    def show_classify_button(file_path):
        classify_b = Button(top, text="Classify Image",command=lambda: classify(file_path), padx=10, pady=5)
        classify_b.configure(background='#24a0ed', foreground='white', font=('consolas', 10, 'bold'), activebackground='#808080')
        classify_b.place(relx=0.79, rely=0.46)
        
    def upload_image():
        try:
            base_dir = os.path.join(os.getcwd(), "static","trafficSignGuide","test images")
            file_path = filedialog.askopenfilename(initialdir=base_dir, title="Select Traffic Sign")
            uploaded = Image.open(file_path)
            uploaded.thumbnail(((top.winfo_width()/2.25), (top.winfo_height()/2.25)))
            im = ImageTk.PhotoImage(uploaded)
            sign_image.configure(image=im)
            sign_image.image = im
            label.configure(text='')
            show_classify_button(file_path)
        except:
            pass
        
    upload = Button(top, text="Upload image", command=upload_image, padx=10, pady=5, activebackground='#808080')
    upload.configure(background='#24a0ed', foreground='#e8e8e8', font=('consolas', 10, 'bold'))
    upload.pack(side=BOTTOM, pady=50)
    sign_image.pack(side=BOTTOM, expand=True)
    label.pack(side=BOTTOM, expand=True)
    heading = Label(top, text="Know Your Traffic Sign", pady=60, font=('consolas', 20, 'bold'))
    heading.configure(background='#191919', foreground='#e8e8e8')
    heading.pack()
    top.mainloop()

    return HttpResponseRedirect('/')

def vehicleDetection(request):

    # OpenCV Python program to detect cars in video frame
    
    # capture frames from a video
    cap = cv2.VideoCapture('./static/vehicleDetection/video.avi')
    
    # Trained XML classifiers describes some features of some object we want to detect
    car_cascade = cv2.CascadeClassifier('./static/vehicleDetection/cars.xml')
    
    # loop runs if capturing has been initialized.
    while True:
        # reads frames from a video
        ret, frames = cap.read()
        
        # convert to gray scale of each frames
        gray = cv2.cvtColor(frames, cv2.COLOR_BGR2GRAY)
        
        # Detects cars of different sizes in the input image
        cars = car_cascade.detectMultiScale(gray, 1.1, 1)
        
        # To draw a rectangle in each cars
        for (x,y,w,h) in cars:
            cv2.rectangle(frames,(x,y),(x+w,y+h),(0,255,255),2)
            cv2.putText(frames,"To Quit press 'q' or 'Esc'",(10,225),cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
        # Display frames in a window 
        cv2.imshow('Vehicle Detection', frames)
        
        # Wait for Esc key or "q" to stop
        key = cv2.waitKey(1) & 0xFF
        if cv2.waitKey(33) == 27 or key == ord("q"):
            break
    
    # De-allocate any associated memory usage
    cv2.destroyAllWindows()
    
    return HttpResponseRedirect('/')    