import sqlite3
import os
from langchain_groq import ChatGroq
from langchain_community.utilities import SQLDatabase
from langchain.chains import create_sql_query_chain
from langchain_community.tools.sql_database.tool import QuerySQLDataBaseTool
from operator import itemgetter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

def setup_database():
    if os.path.exists("college.db"):
        os.remove("college.db")
    
    conn = sqlite3.connect("college.db")
    cursor = conn.cursor()
    
    sql_script = """
    CREATE TABLE departments (department_id INTEGER PRIMARY KEY AUTOINCREMENT, department_name VARCHAR(100) NOT NULL, office_location VARCHAR(50), phone_number VARCHAR(20));
    INSERT INTO departments (department_name, office_location, phone_number) VALUES ('Computer Science', 'Block A', '555-1001'), ('Mathematics', 'Block B', '555-1002'), ('Physics', 'Block C', '555-1003');
    CREATE TABLE majors (major_id INTEGER PRIMARY KEY AUTOINCREMENT, major_name VARCHAR(100) NOT NULL, degree_type VARCHAR(20), department_id INT, FOREIGN KEY (department_id) REFERENCES departments(department_id));
    INSERT INTO majors (major_name, degree_type, department_id) VALUES ('Computer Science', 'BS', 1), ('Data Science', 'MS', 1), ('Applied Mathematics', 'BS', 2);
    CREATE TABLE students (student_id INTEGER PRIMARY KEY AUTOINCREMENT, first_name VARCHAR(50), last_name VARCHAR(50), email VARCHAR(100), date_of_birth DATE, enrollment_year INT, status VARCHAR(20), major_id INT, FOREIGN KEY (major_id) REFERENCES majors(major_id));
    INSERT INTO students (first_name, last_name, email, date_of_birth, enrollment_year, status, major_id) VALUES ('Aarav', 'Patel', 'aarav.patel@uni.edu', '2003-05-12', 2021, 'Active', 1), ('Emily', 'Johnson', 'emily.johnson@uni.edu', '2002-11-22', 2020, 'Active', 3), ('Rahul', 'Mehta', 'rahul.mehta@uni.edu', '2001-08-10', 2019, 'Graduated', 2);
    CREATE TABLE faculty (faculty_id INTEGER PRIMARY KEY AUTOINCREMENT, first_name VARCHAR(50), last_name VARCHAR(50), email VARCHAR(100), title VARCHAR(50), department_id INT, FOREIGN KEY (department_id) REFERENCES departments(department_id));
    INSERT INTO faculty (first_name, last_name, email, title, department_id) VALUES ('John', 'Smith', 'john.smith@uni.edu', 'Professor', 1), ('Linda', 'Brown', 'linda.brown@uni.edu', 'Associate Professor', 2), ('Michael', 'Lee', 'michael.lee@uni.edu', 'Lecturer', 1);
    CREATE TABLE courses (course_id INTEGER PRIMARY KEY AUTOINCREMENT, course_code VARCHAR(20), course_title VARCHAR(100), credits INT, department_id INT, FOREIGN KEY (department_id) REFERENCES departments(department_id));
    INSERT INTO courses (course_code, course_title, credits, department_id) VALUES ('CS101', 'Introduction to Programming', 4, 1), ('CS201', 'Data Structures', 4, 1), ('MATH101', 'Calculus I', 3, 2);
    CREATE TABLE course_offerings (offering_id INTEGER PRIMARY KEY AUTOINCREMENT, course_id INT, faculty_id INT, semester VARCHAR(20), year INT, classroom VARCHAR(20), FOREIGN KEY (course_id) REFERENCES courses(course_id), FOREIGN KEY (faculty_id) REFERENCES faculty(faculty_id));
    INSERT INTO course_offerings (course_id, faculty_id, semester, year, classroom) VALUES (1, 1, 'Fall', 2024, 'A101'), (2, 3, 'Spring', 2025, 'A102'), (3, 2, 'Fall', 2024, 'B201');
    CREATE TABLE enrollments (enrollment_id INTEGER PRIMARY KEY AUTOINCREMENT, student_id INT, offering_id INT, enrollment_date DATE, grade VARCHAR(5), FOREIGN KEY (student_id) REFERENCES students(student_id), FOREIGN KEY (offering_id) REFERENCES course_offerings(offering_id));
    INSERT INTO enrollments (student_id, offering_id, enrollment_date, grade) VALUES (1, 1, '2024-08-15', 'A'), (1, 2, '2025-01-10', NULL), (2, 3, '2024-08-16', 'B'), (3, 2, '2025-01-12', 'A');
    CREATE TABLE attendance (attendance_id INTEGER PRIMARY KEY AUTOINCREMENT, enrollment_id INT, attendance_date DATE, status VARCHAR(20), FOREIGN KEY (enrollment_id) REFERENCES enrollments(enrollment_id));
    INSERT INTO attendance (enrollment_id, attendance_date, status) VALUES (1, '2024-09-01', 'Present'), (1, '2024-09-03', 'Absent'), (2, '2025-01-15', 'Present'), (3, '2024-09-02', 'Present');
    """
    
    cursor.executescript(sql_script)
    conn.commit()
    conn.close()

setup_database()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
db = SQLDatabase.from_uri("sqlite:///college.db")
llm = ChatGroq(temperature=0, model_name="llama3-70b-8192", groq_api_key=GROQ_API_KEY)

execute_query = QuerySQLDataBaseTool(db=db)
write_query = create_sql_query_chain(llm, db)

answer_prompt = PromptTemplate.from_template(
    """Given the following user question, corresponding SQL query, and SQL result, answer the user question.
    Question: {question}
    SQL Query: {query}
    SQL Result: {result}
    Answer: """
)

chain = (
    RunnablePassthrough.assign(query=write_query).assign(
        result=itemgetter("query") | execute_query
    )
    | answer_prompt
    | llm
    | StrOutputParser()
)

print("Chatbot ready. Type 'exit' to quit.")
while True:
    user_input = input("Question: ")
    if user_input.lower() == "exit":
        break
    response = chain.invoke({"question": user_input})
    print(f"Answer: {response}\n")