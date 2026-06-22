"""
Ubuntu服务器部署主程序
用于定时执行基金轮动策略回测并发送企业微信通知

功能：
1. 定时任务调度（每天早上8:00自动执行）
2. 数据获取
3. 多配置回测
4. 交易信号生成
5. 企业微信通知
6. 完善的日志记录和错误处理
"""

import warnings
import os
import sys
import glob
import logging
import logging.handlers
import traceback
import importlib.util
from datetime import datetime
from pathlib import Path

import pandas as pd

warnings.filterwarnings('ignore')

pd.set_option('expand_frame_repr', False)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)

BASE_DIR = Path(__file__).parent.absolute()
LOG_DIR = BASE_DIR / 'data' / 'logs'
DATA_DIR = BASE_DIR / 'data'
STRATEGY_DIR = BASE_DIR / 'strategy'

for dir_path in [LOG_DIR, DATA_DIR / '回测结果', DATA_DIR / '参数搜索结果', DATA_DIR / '参数调优结果']:
    dir_path.mkdir(parents=True, exist_ok=True)


def setup_logger(name: str = 'fund_rotation') -> logging.Logger:
    """
    配置日志记录器
    
    Args:
        name: 日志记录器名称
        
    Returns:
        配置好的日志记录器
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    
    if logger.handlers:
        return logger
    
    log_file = LOG_DIR / f'{name}_{datetime.now().strftime("%Y%m")}.log'
    
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding='utf-8'
    )
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_formatter)
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(console_formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


logger = setup_logger('fund_rotation')


class FundRotationServer:
    """
    基金轮动服务器主类
    负责协调数据获取、回测执行、信号生成和通知发送
    """
    
    def __init__(self):
        self.logger = logger
        self.config = None
        self.notifier = None
        self.start_time = None
        
    def _import_module(self, module_name: str, module_path: str):
        """
        动态导入模块
        
        Args:
            module_name: 模块名称
            module_path: 模块路径
            
        Returns:
            模块对象
        """
        try:
            spec = importlib.util.spec_from_file_location(module_name, module_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
        except Exception as e:
            self.logger.error(f"导入模块 {module_name} 失败: {str(e)}")
            raise
    
    def _load_config(self):
        """
        加载主配置文件
        """
        try:
            config_path = BASE_DIR / 'config.py'
            if config_path.exists():
                self.config = self._import_module('config', str(config_path))
                self.logger.info("主配置文件加载成功")
            else:
                raise FileNotFoundError(f"配置文件不存在: {config_path}")
        except Exception as e:
            self.logger.error(f"加载配置文件失败: {str(e)}")
            raise
    
    def _init_notifier(self):
        """
        初始化企业微信通知器
        """
        try:
            from program.utils.wechat_notifier import WeChatNotifier
            webhook_url = self.config.notification_config.get('webhook_url', '')
            self.notifier = WeChatNotifier(webhook_url)
            self.logger.info("企业微信通知器初始化成功")
        except Exception as e:
            self.logger.error(f"初始化通知器失败: {str(e)}")
            raise
    
    def _get_strategy_configs(self) -> list:
        """
        获取所有策略配置文件
        
        Returns:
            配置文件列表 [(配置名称, 配置路径), ...]
        """
        config_files = []
        
        if STRATEGY_DIR.exists():
            for file_path in STRATEGY_DIR.glob('config_*.py'):
                module_name = file_path.stem
                config_files.append((f'strategy.{module_name}', str(file_path)))
                self.logger.debug(f"发现策略配置: {module_name}")
        
        self.logger.info(f"共发现 {len(config_files)} 个策略配置文件")
        return config_files
    
    def _fetch_data(self) -> bool:
        """
        执行数据获取操作
        
        Returns:
            是否成功
        """
        try:
            self.logger.info("=" * 60)
            self.logger.info("开始执行数据获取...")
            
            from program.utils.get_fund_in_data_ths import main as fetch_data_main
            fetch_data_main()
            
            self.logger.info("数据获取完成")
            return True
            
        except Exception as e:
            self.logger.error(f"数据获取失败: {str(e)}")
            self.logger.error(traceback.format_exc())
            return False
    
    def _run_single_backtest(self, config_module, config_name: str, preloaded_data=None) -> dict:
        """
        执行单个配置的回测
        
        Args:
            config_module: 配置模块
            config_name: 配置名称
            preloaded_data: 预加载数据
            
        Returns:
            回测结果字典
        """
        try:
            self.logger.info(f"开始执行配置 {config_name} 的回测...")
            
            from program.step1_prepare_data import prepare_data
            from program.step2_calculate_factors import calc_factors
            from program.step3_select_fund import select_funds
            from program.step4_simulate_performance import evaluate_strategy_detailed
            
            if preloaded_data is not None:
                self.logger.info("使用预加载数据")
                fund_data = preloaded_data
            else:
                fund_data = prepare_data(config_module)
            
            fund_data_with_factors = calc_factors(config_module)
            
            selection_results = select_funds(config_module, notifier=self.notifier)
            
            if selection_results and "capital_growth" in selection_results:
                capital_growth = selection_results["capital_growth"]
                holdings_df = selection_results.get("holdings", None)
                benchmark_data1 = selection_results.get("benchmark_data1", None)
                benchmark_data2 = selection_results.get("benchmark_data2", None)
                
                if capital_growth is not None:
                    performance_results = {'capital_curve': capital_growth}
                    evaluation_results = evaluate_strategy_detailed(
                        performance_results['capital_curve'], 
                        holdings_df, 
                        config_module, 
                        benchmark_data1, 
                        benchmark_data2
                    )
                    
                    eval_result = evaluation_results['evaluation']
                    self.logger.info(f"配置 {config_name} 回测结果:")
                    self.logger.info(f"  累积净值: {eval_result['cumulative_net_value']:.2f}")
                    self.logger.info(f"  年化收益: {eval_result['annual_return']:.2f}%")
                    self.logger.info(f"  最大回撤: {eval_result['max_drawdown']:.2f}%")
                    
                    last_rebalance_date = selection_results.get('last_rebalance_date', None)
                    self.notifier.send_backtest_notification(
                        evaluation_results, 
                        holdings_df, 
                        config_module, 
                        capital_growth, 
                        last_rebalance_date
                    )
                    
                    return {
                        'config_name': config_name,
                        'evaluation': evaluation_results.get('evaluation'),
                        'monthly_returns': evaluation_results.get('monthly_returns'),
                        'chart_path': evaluation_results.get('chart_path'),
                        'holdings': holdings_df,
                        'fund_data': fund_data,
                        'success': True
                    }
            
            self.logger.warning(f"配置 {config_name} 未能获取资金曲线数据")
            return {
                'config_name': config_name,
                'success': False,
                'error': '未能获取资金曲线数据'
            }
            
        except Exception as e:
            self.logger.error(f"配置 {config_name} 回测执行失败: {str(e)}")
            self.logger.error(traceback.format_exc())
            return {
                'config_name': config_name,
                'success': False,
                'error': str(e)
            }
    
    def _run_all_backtests(self) -> list:
        """
        执行所有配置的回测
        
        Returns:
            所有回测结果列表
        """
        config_files = self._get_strategy_configs()
        
        if not config_files:
            self.logger.warning("未发现任何策略配置文件")
            return []
        
        all_results = []
        shared_data = None
        
        for idx, (config_name, config_path) in enumerate(config_files):
            self.logger.info(f"处理配置 [{idx + 1}/{len(config_files)}]: {config_name}")
            
            try:
                config_module = self._import_module(config_name, config_path)
                
                if idx == 0:
                    result = self._run_single_backtest(config_module, config_name)
                    if result.get('success', False):
                        shared_data = result.get('fund_data')
                else:
                    if shared_data is not None:
                        result = self._run_single_backtest(
                            config_module, 
                            config_name, 
                            preloaded_data=shared_data
                        )
                    else:
                        result = self._run_single_backtest(config_module, config_name)
                
                all_results.append(result)
                
            except Exception as e:
                self.logger.error(f"加载配置 {config_name} 失败: {str(e)}")
                all_results.append({
                    'config_name': config_name,
                    'success': False,
                    'error': f'配置加载失败: {str(e)}'
                })
        
        return all_results
    
    def _send_summary_notification(self, all_results: list):
        """
        发送汇总通知
        
        Args:
            all_results: 所有回测结果
        """
        try:
            if all_results:
                self.notifier.send_multiple_configs_summary(all_results)
                self.logger.info("汇总通知发送成功")
        except Exception as e:
            self.logger.error(f"发送汇总通知失败: {str(e)}")
    
    def _log_summary(self, all_results: list):
        """
        记录汇总日志
        
        Args:
            all_results: 所有回测结果
        """
        successful_results = [r for r in all_results if r.get('success', False)]
        failed_results = [r for r in all_results if not r.get('success', False)]
        
        self.logger.info("=" * 60)
        self.logger.info("回测结果汇总")
        self.logger.info("=" * 60)
        self.logger.info(f"总配置数: {len(all_results)}")
        self.logger.info(f"成功运行: {len(successful_results)}")
        self.logger.info(f"运行失败: {len(failed_results)}")
        
        if successful_results:
            self.logger.info("\n成功运行的配置:")
            for result in successful_results:
                eval_result = result.get('evaluation', {})
                if eval_result:
                    self.logger.info(
                        f"  {result['config_name']}: "
                        f"累积净值={eval_result.get('cumulative_net_value', 0):.2f}, "
                        f"年化收益={eval_result.get('annual_return', 0):.2f}%, "
                        f"最大回撤={eval_result.get('max_drawdown', 0):.2f}%"
                    )
        
        if failed_results:
            self.logger.info("\n运行失败的配置:")
            for result in failed_results:
                self.logger.info(f"  {result['config_name']}: {result.get('error', '未知错误')}")
    
    def run(self):
        """
        主运行函数
        执行完整的回测流程
        """
        self.start_time = datetime.now()
        
        self.logger.info("=" * 60)
        self.logger.info("基金轮动系统启动")
        self.logger.info(f"开始时间: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        self.logger.info("=" * 60)
        
        try:
            self._load_config()
            self._init_notifier()
            
            data_success = self._fetch_data()
            if not data_success:
                self.logger.warning("数据获取失败，但继续执行回测")
            
            all_results = self._run_all_backtests()
            
            self._log_summary(all_results)
            self._send_summary_notification(all_results)
            
        except Exception as e:
            self.logger.critical(f"系统运行发生严重错误: {str(e)}")
            self.logger.critical(traceback.format_exc())
            
            try:
                if self.notifier:
                    self.notifier.send_text_message(
                        f"基金轮动系统运行失败\n"
                        f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                        f"错误: {str(e)}"
                    )
            except Exception as e:  # 修复 P1-02
                self.logger.exception("发送失败通知时出错: %s", e)

        finally:
            end_time = datetime.now()
            duration = end_time - self.start_time
            
            self.logger.info("=" * 60)
            self.logger.info("基金轮动系统运行结束")
            self.logger.info(f"结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
            self.logger.info(f"总耗时: {duration}")
            self.logger.info("=" * 60)


def main():
    """
    主入口函数
    """
    try:
        server = FundRotationServer()
        server.run()
    except KeyboardInterrupt:
        logger.info("用户中断程序运行")
    except Exception as e:
        logger.critical(f"程序异常退出: {str(e)}")
        logger.critical(traceback.format_exc())
        sys.exit(1)


if __name__ == '__main__':
    main()
