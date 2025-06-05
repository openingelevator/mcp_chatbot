#!/bin/bash

mongodb_config=config/mongod.conf
redis_dir=/internfs/zhengdaifeng/agent_app/mcp_chatbot/redis

if [ ! -z $mongodb_config ]; then
    # Wait until previous MongoDB connection (if existed) ends.
    mongodb_started=false
    until $mongodb_started
    do
        if mongod --config ${mongodb_config} | grep -q "successfully"; then
            mongodb_started=true
        else
            echo Waiting for MongoDB connection...
            sleep 5
        fi
    done
    echo "[DATABASE] MongoDB connection established with config: $mongodb_config"
fi

# Shut down previous Redis server if necessary.
if redis-cli ping | grep -q "PONG"; then
    redis-cli shutdown
fi
mkdir -p ${redis_dir}
redis-server --bind 127.0.0.1 --daemonize yes --dir ${redis_dir}
echo "[DATABASE] Redis connection established"