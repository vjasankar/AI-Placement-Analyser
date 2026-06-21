import pandas as pd
print("===== AI Placement Analyzer =====")
print()
df = pd.read_csv("placementdata.csv")
df["ExtracurricularActivities"] = df["ExtracurricularActivities"].map({
    "No": 0,
    "Yes": 1
})

df["PlacementTraining"] = df["PlacementTraining"].map({
    "No": 0,
    "Yes": 1
})

df["PlacementStatus"] = df["PlacementStatus"].map({
    "NotPlaced": 0,
    "Placed": 1
})
df.drop("StudentID",axis=1,inplace=True)
x = df.drop(["PlacementStatus","SSC_Marks","HSC_Marks"], axis=1)
y=df["PlacementStatus"]
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)
model.fit(x_train,y_train)
predictions = model.predict(x_test)
print("MODEL PERFORMANCE")
print("---------------------")
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, predictions)
print("LogisticRegression Accuracy =", round(accuracy,4))
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
precision = precision_score(y_test, predictions)
recall = recall_score(y_test, predictions)
print("Precision =", round(precision,4))
print("Recall =", round(recall,4))
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, predictions)
print("Confusion Matrix:")
print(cm)
placed_students = df[df["PlacementStatus"] == 1]
#Function for prediction
def predict_placement():
    cgpa = float(input("Enter CGPA(out of 10): "))
    internships = int(input("Enter Internships: "))
    projects = int(input("Enter Projects: "))
    workshops = int(input("Enter Workshops/Certifications: "))
    aptitude = int(input("Enter Aptitude Score(out of 100): "))
    softskills = float(input("Enter Soft Skills Rating(out of 5): "))
    extra = int(input("Extracurricular Activities (1=Yes,0=No): "))
    training = int(input("Placement Training (1=Yes,0=No): "))
    

    new_student = pd.DataFrame({
        "CGPA":[cgpa],
        "Internships":[internships],
        "Projects":[projects],
        "Workshops/Certifications":[workshops],
        "AptitudeTestScore":[aptitude],
        "SoftSkillsRating":[softskills],
        "ExtracurricularActivities":[extra],
        "PlacementTraining":[training]
    })

    prediction = model.predict(new_student)

    probability = model.predict_proba(new_student)

    placement_probability = probability[0][1] * 100

    print("\nRESULT")
    print("-------------------")

    if prediction[0] == 1:
        print("Prediction: Placed")
    else:
        print("Prediction: Not Placed")

    print("Placement Probability:", round(placement_probability,2), "%")

    if placement_probability >= 80:
        print("High chance of placement")
        print("Excellent profile. Apply for placements.")

    else:

        if placement_probability >= 50:
            print("Medium chance of placement")
        else:
            print("Low chance of placement")

            print("Suggestions to improve placement chances :")

            if cgpa < placed_students["CGPA"].mean():
                print("- improve CGPA")

            if internships < placed_students["Internships"].mean():
                print("- complete more internships")

            if projects < placed_students["Projects"].mean():
                print("- build more projects")

            if aptitude < placed_students["AptitudeTestScore"].mean():
                print("- improve aptitude score")

            if softskills < placed_students["SoftSkillsRating"].mean():
                print("- improve soft skills")

            if training == 0:
                print("- attend placement training")

while True:
    predict_placement()
    choice = input("Check another student? (yes/no): ").lower()
    if choice != "yes":
        break
