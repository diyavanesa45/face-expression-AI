# app.py
from flask import Flask, render_template, redirect, url_for, request, flash
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user
from pymysql import connect
# from config import Config

app = Flask(__name__)
app.secret_key = 'your_secret_key'  # replace with a secret key
# app.config.from_object(Config)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Database connection function
def get_db_connection():
    return connect(host='localhost',
                   user='root',
                   password='root',
                   db='capstone')


# User model
class User(UserMixin):
    def __init__(self, user_id):
        self.id = user_id

@login_manager.user_loader
def load_user(user_id):
    return User(user_id)

@app.route('/')
def index():
    return redirect(url_for('register'))
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        connection = get_db_connection()
        with connection.cursor() as cursor:
            cursor.execute('INSERT INTO users (username, password) VALUES (%s, %s)', (username, password))
            connection.commit()
        connection.close()
        flash('Registration successful! Please log in.')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        connection = get_db_connection()
        with connection.cursor() as cursor:
            cursor.execute('SELECT * FROM users WHERE username=%s AND password=%s', (username, password))
            user = cursor.fetchone()
            if user:
                login_user(User(user[0]))  # Assuming user ID is the first column
                return redirect(url_for('select_video'))
            else:
                flash('Invalid username or password.')
        connection.close()
    return render_template('login.html')

@app.route('/select_video', methods=['GET', 'POST'])
@login_required
def select_video():
    if request.method == 'POST':
        video_option = request.form['video_option']
        return redirect(url_for('webcam', video_option=video_option))
    return render_template('select_video.html')


from ai_code import show_webcam  # Import the new module
@app.route('/webcam', methods=['GET'])
@login_required
def webcam():
    video_option = request.args.get('video_option')

    # Call the facial expression detection function
    show_webcam(video_option)  # Start processing the video

    return render_template('webcam.html', video_option=video_option)  # You might want to change this


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run()
