"""Entry point: python main.py {train,evaluate,control,validate,report,rollback}"""
import sys

from app.main import main

if __name__ == "__main__":
    sys.exit(main())
