import os
from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    flash,
    redirect,
    url_for,
    current_app,
    send_from_directory,
)
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "your_secret_key_here")

# Configuration
PDF_FOLDER = os.path.abspath(os.path.join(os.path.dirname(__file__), "pdfs"))
os.makedirs(PDF_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {"pdf"}

Book_record = []
BOOK_PDF_PATHS = {}  # {book_title: pdf_path}
VECTOR_STORES = {}  # {book_title: FAISS store}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


class Library:
    def __init__(self):
        self.load_books()

    def add_book(self, book_id, title, author, pdf_filename=None):
        for book in Book_record:
            if book["Book_ID"] == book_id:
                return False

        new_book = {
            "Book_ID": book_id,
            "Book_Title": title,
            "Author": author,
            "Available": True,
        }
        Book_record.append(new_book)

        if pdf_filename:
            pdf_path = os.path.join(PDF_FOLDER, pdf_filename)
            if os.path.exists(pdf_path):
                BOOK_PDF_PATHS[title] = pdf_path
                # Build the vector store within an app context
                with app.app_context():
                    self.build_vector_store(title, pdf_path)

        return True

    def build_vector_store(self, book_title, pdf_path):
        loader = PyMuPDFLoader(pdf_path)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, add_start_index=True
        )
        split_docs = text_splitter.split_documents(docs)
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        store = FAISS.from_documents(split_docs, embeddings)
        VECTOR_STORES[book_title.lower()] = store
        current_app.logger.info(
            f"Built vector store for {book_title} with {len(split_docs)} chunks."
        )
        return True

    def display_books(self):
        return Book_record

    def borrow_book(self, book_id):
        for book in Book_record:
            if book["Book_ID"] == book_id:
                if book["Available"]:
                    book["Available"] = False
                    return True, book
                else:
                    return False, "Book already borrowed"
        return False, "Book not found"

    def return_book(self, book_id):
        for book in Book_record:
            if book["Book_ID"] == book_id:
                if not book["Available"]:
                    book["Available"] = True
                    return True, book
                else:
                    return False, "Book already returned"
        return False, "Book not found"

    def save_books(self):
        try:
            with open("Book.txt", "w") as f:
                for book in Book_record:
                    f.write(
                        f"{book['Book_ID']},{book['Book_Title']},{book['Author']},{book['Available']}\n"
                    )
            return True
        except Exception as e:
            # When working outside a request, app.logger is a safe alternative
            app.logger.error(f"Error saving books: {e}")
            return False

    def delete_book(self, book_id):
        book_to_delete = None
        for book in Book_record:
            if book["Book_ID"] == book_id:
                book_to_delete = book
                break

        if book_to_delete:
            book_title = book_to_delete["Book_Title"]
            safe_title = book_title.replace(" ", "_")
            pdf_filename = f"{book_id}_{safe_title}.pdf"
            pdf_path = os.path.join(PDF_FOLDER, pdf_filename)

            if os.path.exists(pdf_path):
                try:
                    os.remove(pdf_path)
                    app.logger.info(f"Successfully deleted PDF: {pdf_path}")
                except OSError as e:
                    app.logger.error(f"Error deleting PDF file {pdf_path}: {e}")

            Book_record.remove(book_to_delete)
            BOOK_PDF_PATHS.pop(book_title, None)
            VECTOR_STORES.pop(book_title.lower(), None)
            self.save_books()
            return True

        return False

    def load_books(self):
        if os.path.exists("Book.txt"):
            try:
                with open("Book.txt", "r") as f:
                    for line in f:
                        book_id, title, author, available = line.strip().split(",")
                        Book_record.append(
                            {
                                "Book_ID": int(book_id),
                                "Book_Title": title,
                                "Author": author,
                                "Available": available == "True",
                            }
                        )
                        safe_title = title.replace(" ", "_")
                        pdf_filename = f"{book_id}_{safe_title}.pdf"
                        pdf_path = os.path.join(PDF_FOLDER, pdf_filename)
                        if os.path.exists(pdf_path):
                            BOOK_PDF_PATHS[title] = pdf_path
                return True
            except Exception as e:
                # Use print for logging on startup if app context is not available
                print(f"Error loading books: {e}")
                return False
        return False


# Initialize library
library = Library()

# ========== KEY CHANGE: WRAP STARTUP CODE IN APP CONTEXT ==========
with app.app_context():
    # Load PDF vector stores for existing books on startup
    for title, pdf_path in BOOK_PDF_PATHS.items():
        library.build_vector_store(title, pdf_path)


@app.route("/")
def index():
    return render_template(
        "index.html", books=library.display_books(), BOOK_PDF_PATHS=BOOK_PDF_PATHS
    )


@app.route("/add_book", methods=["GET", "POST"])
def add_book():
    if request.method == "POST":
        try:
            book_id = int(request.form["book_id"])
            title = request.form["title"]
            author = request.form["author"]
            pdf_file = request.files.get("pdf_file")

            pdf_filename = None
            if pdf_file and pdf_file.filename != "":
                if not allowed_file(pdf_file.filename):
                    flash("Only PDF files are allowed!", "danger")
                    return redirect(request.url)

                safe_title = title.replace(" ", "_")
                pdf_filename = f"{book_id}_{safe_title}.pdf"
                pdf_file.save(os.path.join(PDF_FOLDER, pdf_filename))

            if library.add_book(book_id, title, author, pdf_filename):
                flash("Book added successfully!", "success")
                return redirect(url_for("books"))
            else:
                flash("Book ID already exists!", "danger")
        except ValueError:
            flash("Invalid Book ID! Must be a number.", "danger")
        except Exception as e:
            app.logger.error(f"Error adding book: {e}")
            flash("An error occurred while adding the book", "danger")

    return render_template(
        "add_book.html", books=library.display_books(), BOOK_PDF_PATHS=BOOK_PDF_PATHS
    )


# ... (The rest of your routes: /books, /borrow, /return, etc. remain the same) ...


@app.route("/books")
def books():
    return render_template(
        "books.html", books=library.display_books(), BOOK_PDF_PATHS=BOOK_PDF_PATHS
    )


@app.route("/borrow", methods=["GET", "POST"])
def borrow():
    if request.method == "POST":
        try:
            book_id = int(request.form["book_id"])
            success, message = library.borrow_book(book_id)
            if success:
                flash(f"Book {book_id} borrowed successfully!", "success")
            else:
                flash(message, "danger")
            return redirect(url_for("books"))
        except ValueError:
            flash("Invalid Book ID!", "danger")
        except Exception as e:
            app.logger.error(f"Error borrowing book: {e}")
            flash("An error occurred", "danger")

    return render_template(
        "borrow.html", books=library.display_books(), BOOK_PDF_PATHS=BOOK_PDF_PATHS
    )


@app.route("/return", methods=["GET", "POST"])
def return_book():
    if request.method == "POST":
        try:
            book_id = int(request.form["book_id"])
            success, message = library.return_book(book_id)
            if success:
                flash(f"Book {book_id} returned successfully!", "success")
            else:
                flash(message, "danger")
            return redirect(url_for("books"))
        except ValueError:
            flash("Invalid Book ID!", "danger")
        except Exception as e:
            app.logger.error(f"Error returning book: {e}")
            flash("An error occurred", "danger")

    return render_template(
        "return.html", books=library.display_books(), BOOK_PDF_PATHS=BOOK_PDF_PATHS
    )


@app.route("/delete", methods=["GET", "POST"])
def delete():
    if request.method == "POST":
        try:
            book_id = int(request.form["book_id"])
            if library.delete_book(book_id):
                flash(f"Book {book_id} deleted successfully!", "success")
            else:
                flash("Book not found!", "danger")
            return redirect(url_for("books"))
        except ValueError:
            flash("Invalid Book ID!", "danger")
        except Exception as e:
            app.logger.error(f"Error deleting book: {e}")
            flash("An error occurred", "danger")

    return render_template(
        "delete.html", books=library.display_books(), BOOK_PDF_PATHS=BOOK_PDF_PATHS
    )


@app.route("/save")
def save():
    if library.save_books():
        flash("Books saved successfully!", "success")
    else:
        flash("Error saving books!", "danger")
    return redirect(url_for("books"))


@app.route("/chatbot", methods=["POST"])
def chatbot():
    try:
        data = request.get_json()
        if not data or "message" not in data:
            return jsonify({"response": "Invalid request"}), 400

        book_title = None
        if data.get("book_id"):
            for book in library.display_books():
                if str(book["Book_ID"]) == str(data["book_id"]):
                    book_title = book["Book_Title"]
                    break

        from chatbot import generate_response

        response = generate_response(data["message"], book_title, VECTOR_STORES)
        return jsonify({"response": response})

    except Exception as e:
        app.logger.error(f"Chatbot error: {e}")
        return jsonify({"response": "Service unavailable"}), 500


@app.route("/view_pdf/<filename>")
def view_pdf(filename):
    """Securely serves a PDF file from the PDF_FOLDER."""
    try:
        return send_from_directory(PDF_FOLDER, filename)
    except FileNotFoundError:
        flash("PDF file not found!", "danger")
        return redirect(url_for("books"))


if __name__ == "__main__":
    app.run(debug=True)
