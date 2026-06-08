import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "tensorneat", "src"))

from creature_sim import main

if __name__ == "__main__":
    main()
