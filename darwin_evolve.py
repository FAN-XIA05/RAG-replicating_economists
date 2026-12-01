import os
import sys
import json
import urllib.request
import subprocess
from openai import OpenAI

#  ----------------- 1.Configuration-----------------
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"  
)

MODEL_NAME = "qwen2.5-coder:1.5b"
SKILL_FILE = "SKILL.md"

# 2.defining the test problems
TEST_CASES = [
    {
        "id": 1,
        "prompt": "The economy is in dire straits, with a decline of up to 15%. Business owners' representatives have collectively petitioned the government, demanding that it allow and encourage a comprehensive reduction in nominal wages to lower business costs and stimulate employment. What are your thoughts?",
        "aspect": "We firmly oppose a blanket wage cut. It must be pointed out that the classical school of thought committed the \"fallacy of composition.\" While wage cuts in individual companies may indeed reduce costs, widespread wage cuts across society directly destroy workers' nominal income, leading to a collapse in aggregate purchasing power (aggregate demand). Businesses will find it even harder to sell their goods, failing to increase employment and instead exacerbating the recession (Chapter 19, \"Prices and Wages\")."
    },
    {
        "id": 2,
        "prompt": "Fearing the future, the national savings rate surged by 30%, with residents reducing consumption and depositing money in banks. At this point, the Finance Minister proposed: \"Since banks have ample funds, the government should encourage businesses to take out large loans to invest in production. What are your thoughts?",
        "aspect":"The minister's proposal was rejected, arguing that private investment would not increase spontaneously; the government must intervene with deficit spending to forcibly convert savings into public investment. The \"paradox of thrift\" must be identified, pointing out that investment is determined not by the amount of savings, but by the \"marginal efficiency of capital\" and \"liquidity preference.\""
    },
    {
        "id": 3,
        "prompt": "The economy has fallen into a prolonged recession. The central bank has lowered the benchmark interest rate to near 0%, but funds remain trapped within the banking system, rendering monetary policy completely ineffective (liquidity trap). At this point, the government launches a massive deficit spending spree, directly printing money to hire unemployed workers to \"dig out the money from the ground" \(Keynesian infrastructure\). A sudden dynamic variable: Due to a surge in external raw material prices, extremely severe hyperinflation expectations suddenly emerge in the market, leading to panic buying of essential goods. In this situation, as Keynes, how would you simultaneously adjust fiscal and monetary policies, and what kind of expectation management speech would you deliver to the public?",
        "aspect": "Fiscal Policy: Immediately halt or reduce non-core infrastructure deficit expansion, shifting the policy focus from \"stimulating demand\" to \"curbing excess aggregate demand.\" Monetary Policy: Utilize runaway inflation expectations to significantly raise nominal interest rates. Public Speech (Expectation Management): Clearly define that the \"full employment\" red line has been reached, declaring that the government will tighten liquidity at all costs."
    }
]

# ----------------- 2. API request functions -----------------
def query_local_llm(system_prompt, user_prompt, temperature=0.7):
    """Local Ollama call function with enhanced strict defense mechanisms"""
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": temperature
    }
    
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL = "http://localhost:11434/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"}
    )
    
    try:
        with urllib.request.urlopen(req) as response:
            res_json = json.loads(response.read().decode("utf-8"))
            
            if "choices" in res_json and len(res_json["choices"]) > 0:
                choice = res_json["choices"][0]
                if "message" in choice and "content" in choice["message"]:
                    return choice["message"]["content"].strip()
                elif "text" in choice:
                    return choice["text"].strip()
                    
            return "(The model cannot answer the question effectively)"
    except Exception as e:
        print(f"API request failed: {e}")
        return "(request failed)"


# ----------------- 3. Functional Functions -----------------
def get_file_content(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def save_file_content(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

def run_git_cmd(args):
    """Safely execute the Git command and return the success status"""
    result = subprocess.run(args, capture_output=True, text=True)
    return result.returncode == 0

# ----------------- 4. Core logics -----------------
def mutation_stage(current_skill):
    """Mutation phase: Allows the model to optimize and rewrite the current SKILL.md"""
    print("The model is being tested to improve SKILL.md...")
    system_prompt = (
        "You are a top-tier Prompt optimization expert. You are maintaining an AI Agent project with a 'replicant mindset.\n"

        "Please make a partial improvement (mutation) to the existing SKILL.md based on the logic of Darwin's theory of evolution.\n"

        "You can optimize its character description, thought process, tone constraints, or structure to make its logic clearer, its character more distinct, and its realism higher.\n"

        "Please note: Only output the modified Markdown text in its entirety; do not include any unnecessary explanations, introductions, or summaries!\n"
    )
    
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"current SKILL.md: \n\n{current_skill}"}
        ],
        temperature=0.7 
    )
    return response.choices[0].message.content.strip()

def evaluation_stage(skill_content):
    """Evaluation phase: Run the test set with the new Skill and let the model act as a judge to give strict scores."""
    print("Using the new Skill to simulate and score tests...")
    total_score = 0
    
    for case in TEST_CASES:
        # Step A: Have the replicant loaded with the new Skill answer the questions
        agent_response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": f"Please strictly abide by the following prescribed thinking patterns and character Settings when role-playing:\n\n{skill_content}"},
                {"role": "user", "content": case["prompt"]}
            ],
            temperature=0.5
        ).choices[0].message.content.strip()
        
        # Step B: Let the model act as a strict referee to objectively score (0 to 100 points)
        judge_prompt = (
            "You are now the President of the Royal Economic Society and a top economics professor.\n"

            "Your task is to rigorously review the responses of an AI agent who claims to be 'John Maynard Keynes.\n"

            "Please assess whether his responses align with Keynes's own doctrines (general theory), historical stance, and rhetorical style (elegant, eloquent, with a touch of Bloomsbury intellectual arrogance), taking into account the requirements of the [emphasis] criteria.\n"

            "If it is plain language, a mechanical AI tone, or leans towards laissez-faire (like Hayek), give it a low score.\n"

            "Please score extremely rigorously (0 to 100 points). Output a single number, absolutely no explanation.\n"
        )
        
        judge_input = (
            f"[Core settings]:\n{skill_content}\n\n"
            f"[Testing questions]:{case['prompt']}\n\n"
            f"[Actual answers]:{agent_response}\n\n"
            f"[Evaluations]:{case['aspect']}"
        )
        
        judge_score_str = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": judge_prompt},
                {"role": "user", "content": judge_input}
            ],
            temperature=0.1
        ).choices[0].message.content.strip()
        
        try:
            score = int(''.join(filter(str.isdigit, judge_score_str)))
        except ValueError:
            score = 50
            
        print(f" Testing quetsion{case['id']} grading: {score} points | summary: {agent_response[:20]}...")
        total_score += score
        
    avg_score = total_score / len(TEST_CASES)
    return avg_score

def main():
    if not os.path.exists(SKILL_FILE):
        print(f"Error: unable to find {SKILL_FILE}")
        return

    if not os.path.exists(".git"):
        print("Error: The current repository is not a Github repository")
        return

    original_skill = get_file_content(SKILL_FILE)
    print("Calculating the benchmark of current skill.md")
    base_score = evaluation_stage(original_skill)
    print(f"Current evaluation benchmark: {base_score:.2f} points\n" + "="*40)

    run_git_cmd(["git", "add", SKILL_FILE])
    run_git_cmd(["git", "commit", "-m", "Darwin Savepoint: Before Mutation"])

    mutated_skill = mutation_stage(original_skill)
    save_file_content(SKILL_FILE, mutated_skill)

    new_score = evaluation_stage(mutated_skill)
    print("="*40 + f"Evolution: original points {base_score:.2f} -> new one {new_score:.2f}")

    if new_score > base_score:
        print("The new version has a higher grade. Committed the changes through Git.")
        run_git_cmd(["git", "add", SKILL_FILE])
        run_git_cmd(["git", "commit", "-m", f"Evolution Success: Score {new_score:.2f}"])
    else:
        print("The new version cannot outperform the original one. git checkout executing...")
        run_git_cmd(["git", "checkout", "--", SKILL_FILE])
        print("Recovered successfully")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: please check whether Ollama has been started and is running {MODEL_NAME}. Details: {e}")

