pipeline {
    agent any
    stages {
        stage('Pull Code') {
            steps {
                git branch: 'main', url: 'https://github.com/haseebbot/health-assistant.git'
            }
        }
        stage('Build Docker Image') {
            steps {
                sh 'docker build -t health-assistant-health-assistant:latest .'
            }
        }
        stage('Deploy Container') {
            steps {
                sh 'docker compose up -d --no-deps --force-recreate health-assistant'
            }
        }
    }
}
