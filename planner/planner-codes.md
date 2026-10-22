I have started a plan to build an abstraction around model and tool selection in my AI system. Here is the current code:

=====

gfind planner \( -path "planner/tools" -o -path "planner/tests" -o -path "planner/javascript" \) -prune -o -name "*.py" -print -exec cat {} \; -printf "\n=====\n"
