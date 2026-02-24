from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

# Load models with error handling
try:
    clf = pickle.load(open("classification_model.pkl", "rb"))
    reg = pickle.load(open("regression_model.pkl", "rb"))
    print("✅ Models loaded successfully!")
except FileNotFoundError as e:
    print(f"❌ Error loading models: {e}")
    print("Make sure you run the training script first!")
    raise

def calculate_grade(marks):
    if marks >= 90:
        return "A+"
    elif marks >= 80:
        return "A"
    elif marks >= 70:
        return "B"
    elif marks >= 60:
        return "C"
    elif marks >= 50:
        return "D"
    else:
        return "F"

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form data with validation
        attendance = request.form.get("Attendance", "").strip()
        assignment = request.form.get("Assignment", "").strip()
        internal = request.form.get("Internal", "").strip()
        study_hours = request.form.get("StudyHours", "").strip()
        previous_gpa = request.form.get("PreviousGPA", "").strip()
        
        # Check for empty values
        if not all([attendance, assignment, internal, study_hours, previous_gpa]):
            return render_template("index.html", error="Please fill all fields!")
        
        # Convert to float
        data = [
            float(attendance),
            float(assignment),
            float(internal),
            float(study_hours),
            float(previous_gpa)
        ]
        
        # Make predictions
        final_marks = reg.predict([data])[0]
        result = clf.predict([data])[0]
        grade = calculate_grade(final_marks)
        
        # Ensure marks don't exceed 100
        final_marks = min(final_marks, 100)
        
        return render_template("index.html",
                               marks=round(final_marks, 2),
                               result=result,
                               grade=grade)
    
    except ValueError as e:
        return render_template("index.html", 
                               error=f"Invalid input! Please enter numbers only. Error: {str(e)}")
    
    except Exception as e:
        return render_template("index.html", 
                               error=f"Something went wrong: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)