def get_user_by_id(user_id):
    """Get user from database - SAFE using parameterized query."""
    import sqlite3
    conn = sqlite3.connect('users.db')
    cursor = conn.cursor()
    
    # SAFE: Parameterized query
    cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
    
    result = cursor.fetchone()
    conn.close()
    return result