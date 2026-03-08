from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REMOTE_URL = "https://github.com/Lovancary/202231990528wanggexuan.git"


def run_git(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        shell=False,
    )
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip())
    if check and result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, result.args, result.stdout, result.stderr)
    return result


def git_available() -> bool:
    try:
        result = subprocess.run(
            ["git", "--version"],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            shell=False,
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False


def ask_input(prompt: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{prompt}{suffix}: ").strip()
    if value:
        return value
    return default or ""


def ensure_git_repo() -> None:
    if (PROJECT_ROOT / ".git").exists():
        print("检测到当前项目已经是 git 仓库，跳过 git init。")
        return
    print("当前项目还不是 git 仓库，正在初始化...")
    run_git(["init"])


def ensure_remote(remote_url: str) -> None:
    result = run_git(["remote", "get-url", "origin"], check=False)
    if result.returncode == 0:
        current_url = result.stdout.strip()
        if current_url == remote_url:
            print(f"origin 已存在: {current_url}")
            return

        print(f"检测到已有 origin: {current_url}")
        answer = ask_input("是否改成新的远程地址？输入 y 确认", "y").lower()
        if answer != "y":
            print("保留原有 origin，不做修改。")
            return
        run_git(["remote", "set-url", "origin", remote_url])
        print(f"已更新 origin 为: {remote_url}")
        return

    run_git(["remote", "add", "origin", remote_url])
    print(f"已添加 origin: {remote_url}")


def commit_all(commit_message: str) -> None:
    print("正在添加全部文件...")
    run_git(["add", "-A"])

    print("正在创建提交...")
    result = run_git(["status", "--short"], check=False)
    if not result.stdout.strip():
        print("当前没有可提交的变更。")
        return

    commit_result = run_git(["commit", "-m", commit_message], check=False)
    if commit_result.returncode != 0:
        stderr = (commit_result.stderr or "").lower()
        stdout = (commit_result.stdout or "").lower()
        if "nothing to commit" in stderr or "nothing to commit" in stdout:
            print("没有新的内容需要提交。")
            return
        raise subprocess.CalledProcessError(
            commit_result.returncode,
            commit_result.args,
            commit_result.stdout,
            commit_result.stderr,
        )


def push_main(remote_url: str) -> None:
    print("正在切换默认分支到 main...")
    run_git(["branch", "-M", "main"])

    ensure_remote(remote_url)

    print("正在推送到 GitHub...")
    run_git(["push", "-u", "origin", "main"])


def main() -> int:
    print(f"项目目录: {PROJECT_ROOT}")
    print("这个脚本会把当前项目全部提交并推送到 GitHub。")

    if not git_available():
        print("未检测到 git，请先确认 git 已正确安装并加入 PATH。")
        return 1

    remote_url = ask_input("请输入 GitHub 仓库地址", DEFAULT_REMOTE_URL)
    commit_message = ask_input("请输入提交说明", "Initial commit")

    confirm = ask_input("确认开始上传？输入 y 继续", "y").lower()
    if confirm != "y":
        print("已取消。")
        return 0

    try:
        ensure_git_repo()
        commit_all(commit_message)
        push_main(remote_url)
    except subprocess.CalledProcessError:
        print("\n上传失败，请根据上面的 git 输出检查问题。")
        print("常见原因：")
        print("1. 还没有登录 GitHub。")
        print("2. git 用户名或邮箱未配置。")
        print("3. 仓库里有超大文件，GitHub 拒绝推送。")
        print("4. 远程仓库地址填错。")
        return 1

    print("\n上传完成。")
    print(f"仓库地址: {remote_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
