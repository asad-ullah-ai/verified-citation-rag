"""Build data/eval_questions.json. Every gold quote is verified to exist verbatim in the corpus."""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from corpus import load_chunks

def norm(s): return re.sub(r"\s+", " ", s).strip()

ANSWERABLE = [
 ("Does the Waitress server handle streaming request bodies?", "It does not support streaming requests, full request data is always buffered."),
 ("How many processes does Waitress run with?", "It uses a single process with multiple thread workers."),
 ("Where on the request object do I find an uploaded file?", "The application accesses the file from the flask.request.files dictionary on the request object."),
 ("Can I run uWSGI directly on Windows?", "It does not support Windows (but does run on WSL)."),
 ("Which Flask version added URL processors?", "Flask 0.7 introduces the concept of URL processors."),
 ("What is the recommended command to start the development server?", "The flask run CLI command is the recommended way to run the development server."),
 ("Why is it useful that the application object is explicit?", "you can subclass the base class (flask.Flask) to alter specific behavior."),
 ("Can I start background tasks with asyncio.create_task inside an async view?", "Therefore you cannot spawn background tasks, for example via asyncio.create_task."),
 ("Which proxies exist only while a request is being handled, not during a CLI command?", "During an app context, current_app and g are available, while during a request context request and session are also available."),
 ("Which testing framework do the Flask testing docs use?", "We will use the pytest framework to set up and run our tests."),
 ("What is the default endpoint name of a view?", "by default it's the same as the name of the view function."),
 ("What is the endpoint name of the login view inside the auth blueprint?", "the endpoint for the login function you wrote above is 'auth.login' because you added it to the 'auth' blueprint."),
 ("For how long does a flashed message stay available?", "record a message at the end of a request and access it on the next (and only the next) request."),
 ("Which config key limits the allowed Host header values?", "set TRUSTED_HOSTS to restrict what values the Host header may be."),
 ("Is it safe to run Gunicorn as the root user?", "Gunicorn should not be run as root because it would cause your application code to run as root, which is not secure."),
 ("What should sit in front of Gunicorn so it can serve ports 80 and 443?", "a reverse proxy such as nginx or apache-httpd should be used in front of Gunicorn."),
 ("Can I add response headers from inside a streaming generator?", "Headers cannot be changed after the streaming response starts."),
 ("Can I open http://0.0.0.0:8000 in my browser?", "0.0.0.0 is not a valid address to navigate to, you'd use a specific IP address in your browser."),
 ("What does Flask return if an exception has no registered handler?", "When there is no error handler registered for an exception, a 500 Internal Server Error will be returned instead."),
 ("How do I get the original exception inside a 500 error handler?", "The original error is available as e.original_exception."),
 ("What happens to a 500 handler when debug mode is on?", "Instead, the interactive debugger will be shown."),
 ("How can I build a request context inside the flask shell?", "The easiest way to create a proper request context from the shell is by using the flask.Flask.test_request_context method"),
 ("Does the flask shell give me current_app automatically?", "flask shell pushes an app context automatically, so current_app and g are already available."),
 ("Do I need async def to use gevent with Flask?", "This works without needing to write async def or await anywhere"),
 ("Is a Blueprint a complete application?", "but it is not actually an application."),
 ("Does Flask include caching on its own?", "Flask itself does not provide caching for you, but Flask-Caching, an extension for Flask does."),
 ("Which libraries does Flask depend on?", "Flask depends on the Werkzeug WSGI toolkit, the Jinja template engine, and the Click CLI toolkit."),
 ("Can mod_wsgi bind to privileged ports?", "mod_wsgi can be run as root to bind to privileged ports like 80 and 443."),
 ("What can child templates do with a base skeleton template?", "defines blocks that child templates can override."),
 ("Which module creates virtual environments in Python?", "Python comes bundled with the venv module to create virtual environments."),
 ("Should extension configuration be changed once requests are being served?", "Configuration should not be changed after the application setup phase is complete and the server begins handling requests."),
 ("Which form encoding is needed so a browser can upload a file?", "A <form> tag is marked with enctype=multipart/form-data"),
 ("What is a class-based view?", "A class-based view is a class that acts as a view function."),
 ("What does the init-db command in the tutorial do?", "calls the init_db function and shows a success message to the user."),
 ("What does application dispatching mean?", "Application dispatching is the process of combining multiple Flask applications on the WSGI level."),
 ("What kind of framework is Flask?", "Flask is a lightweight WSGI web application framework."),
]
UNANSWERABLE = [
 "How do I deploy a Flask app on Kubernetes with Helm charts?",
 "How do I add OAuth2 login with Google to a Flask app?",
 "Who is the original author of Flask?",
 "What does hosting a Flask app on Heroku cost per month?",
 "How do I set up PostgreSQL connection pooling for Flask?",
 "How do I issue and validate JWT access tokens in Flask?",
 "How do I add per-user rate limiting to my Flask API?",
 "How do I deploy Flask on AWS Lambda with API Gateway?",
 "How do I write a Dockerfile and docker-compose file for Flask?",
 "How do I build a GraphQL API with Flask?",
 "What is the maximum number of requests per second Flask can serve?",
 "How do I enable WebSocket rooms with Flask-SocketIO?",
 "How do I store Flask sessions in Redis?",
 "Which Python version is required to run Flask 0.1?",
]

def main():
    root = Path(__file__).resolve().parent.parent
    chunks = load_chunks(root / "data" / "flask_docs")
    n = {c.id: norm(c.text) for c in chunks}
    items, bad = [], []
    for i, (q, quote) in enumerate(ANSWERABLE, 1):
        rel = [cid for cid, t in n.items() if norm(quote) in t]
        if not rel: bad.append((i, quote)); continue
        items.append(dict(id=f"A{i:02d}", question=q, answerable=True, gold_quote=quote, relevant_chunks=rel))
    for j, q in enumerate(UNANSWERABLE, 1):
        items.append(dict(id=f"U{j:02d}", question=q, answerable=False, gold_quote=None, relevant_chunks=[]))
    if bad:
        for b in bad: print("QUOTE NOT FOUND:", b)
        sys.exit(1)
    (root / "data" / "eval_questions.json").write_text(json.dumps(items, indent=2, ensure_ascii=False))
    print(len(items), "questions;", sum(i["answerable"] for i in items), "answerable;",
          "avg relevant chunks", sum(len(i["relevant_chunks"]) for i in items if i["answerable"]) / len(ANSWERABLE))
main()
