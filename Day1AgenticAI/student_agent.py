#1.What is Artificial Intelligence?
#Ans: Artificial Intelligence is the ability of a machine or computer program to perform tasks that normally require human intelligence, such as learning, reasoning, understanding language, recognizing patterns, making decisions, and solving problems.

#2.What is an AI?
#An AI agent is an AI-powered assistant that can not only think and give answers but also perform tasks on behalf of a user.

#3.What is the difference between a chatbot and an AI agent?
# A chatbot mainly answers questions and responds to user messages.
# An AI agent not only answers questions but also makes decisions and performs tasks to achieve a goal.

#4.What does autonomous decision-making mean?
# Autonomous decision-making is the ability of a system to make decisions and take actions on its own without continuous human guidance.

# 5. Student Extension Task
# Add at least TWO features. Use the space below to record your selected features and explain how you implemented them.
# Feature 1: 
# I added a course recommendation feature that suggests useful courses based on a student's career goals. 
# When the user asks about courses, the agent recommends topics such as Python, Data Structures, SQL, Web Development, 
# and Cloud Computing to help improve technical skills and placement opportunities.

# Feature 2: Project Ideas
# I added a project idea feature that provides students with practical project suggestions. When the user asks for project 
# ideas, the agent recommends projects such as an AI Proctoring System, Plant Disease Detection System, Smart Alarm System, 
# and Weather Forecast App to help students gain hands-on experience and strengthen their resumes.

# 6. Knowledge Check – Multiple-Choice Questions
    # 1.What is the main purpose of an AI agent?
    # Answer: B. Work toward a goal by observing, deciding and acting

    # 2.Which component helps an agent perform an external task?
    # Answer: A. Tool

    # 3.What is the role of memory in an AI agent?
    # Answer: B. Retain relevant previous information

    # 4.Which programming language is used in this practical?
    # Answer: C. Python

    # 5.What can distinguish an AI agent from a basic rule-based chatbot?
    # Answer: A. It can plan and take actions using tools


# How the program works:
# The AI Student Assistant works by taking a question from the user and converting it into lowercase for easy comparison. 
# The program checks the user's input using conditional statements (if-elif-else) to identify keywords such as timing, 
# assignment, placement, exam, course, or project. Based on the detected keyword, it provides a relevant response. 
# The program runs continuously inside a while loop, allowing the user to ask multiple questions. If the user enters "exit", 
# the program stops and displays a thank-you message. This assistant helps students by providing information, recommendations, 
# and guidance based on their queries.


# 10. Student Reflection
# What was the most challenging part of this task?
# Adding new features and making sure the program responded correctly to different questions.

# What feature would you add next, and why?
# I would add a GPA calculator because it can help students quickly calculate their academic performance.

# What is one real-world problem that could be solved using an AI agent?
# An AI agent can help students by answering academic questions and providing study-related guidance.
def student_agent(question):
    question = question.lower()

    if "timing" in question:
        return "College timing is 9 AM to 4 PM."

    elif "assignment" in question:
        return "Please check your subject assignment deadline."

    elif "placement" in question:
        return "Start preparing aptitude, Python, DSA, and communication skills."

    elif "exam" in question:
        return "Prepare unit-wise notes and practice previous year questions."

    # New Capability 1
    elif "course" in question:
        return ("For a software career, learn Python, Data Structures, SQL, "
                "Web Development, and Cloud Computing.")

    # New Capability 2
    elif "project" in question:
        return ("Project Ideas: AI Proctoring System, Plant Disease Detection, "
                "Smart Alarm, Weather Forecast App.")


    else:
        return "Sorry, I need more information."


print("===== AI STUDENT ASSISTANT =====")

while True:
    user_input = input("\nAsk your question: ")

    if user_input.lower() == "exit":
        print("Thank you!")
        break

    response = student_agent(user_input)
    print("Agent:", response)