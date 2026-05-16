def search_users(name):
    import sqlite3
    db = sqlite3.connect('app.db')
    cur = db.cursor()
    cur.execute("SELECT * FROM users WHERE name = '" + name + "'")
    return cur.fetchall()