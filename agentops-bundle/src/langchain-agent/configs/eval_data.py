eval_data = [
    {
        "inputs": {
            "messages": [
                {
                    "role": "user",
                    "content": "hi", #<- Put the question here
                }
            ]
        },
        "expectations": {
            "expected_response": """Hi, How can i assist you today?.""" #<- Put the expected response here
        },
    },
    {
        "inputs": {
            "messages": [
                {
                    "role": "user",
                    "content": "hi",
                }
            ]
        },
        "expectations": {
            "expected_response": """Hi, How can i assist you today?."""
        },
    }
]
