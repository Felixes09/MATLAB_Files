clear all
clc
%% 参数定义
%% 机械臂为六自由度机械臂
%角度转换
angle=pi/180;  %度

%D-H参数表
theta1 = pi/2;    D1 =0;            A1 = 0;           alpha1 = 0;          offset1 = 0;
theta2 = 0;       D2 = 0.14909;     A2 = 0;           alpha2 = -pi/2;      offset2 = 0;
theta3 = -pi/2;   D3 = 0;           A3 = 0.4318;      alpha3 = 0;          offset3 = 0;
theta4 = 0;       D4 = 0.43307;     A4 = 0.02032;     alpha4 = -pi/2;      offset4 = 0;
theta5 = 0;       D5 = 0;           A5 = 0;           alpha5 = pi/2;       offset5 = 0;
theta6 = 0;       D6 = 0;           A6 = 0;           alpha6 = -pi/2;      offset6 = 0;

%% MDH法建立模型,关节转角，关节距离，连杆长度，连杆转角，关节类型（0转动，1移动）
L(1) = Link([theta1, D1, A1, alpha1, 0, offset1], 'modified');
L(2) = Link([theta2, D2, A2, alpha2, 0, offset2], 'modified');
L(3) = Link([theta3, D3, A3, alpha3, 0, offset3], 'modified');
L(4) = Link([theta4, D4, A4, alpha4, 0, offset4], 'modified');
L(5) = Link([theta5, D5, A5, alpha5, 0, offset5], 'modified');
L(6) = Link([theta6, D6, A6, alpha6, 0, offset6], 'modified');

% 定义关节范围
L(1).qlim =[-160*angle, 160*angle];
L(2).qlim =[-225*angle, 45*angle];
L(3).qlim =[-45*angle, 225*angle];
L(4).qlim =[-110*angle, 170*angle];
L(5).qlim =[-100*angle, 100*angle];
L(6).qlim =[-266*angle, 266*angle];

%% 显示机械臂
robot0 = SerialLink(L,'name','six');
f = 1 ;                                %画在第1张图上
theta = [pi/2 0 -pi/2 0 0 0];                %初始关节角度 theta = [pi/2 0 -pi/2 0 0 0];    
figure(f)
view(3);%%三维视图
robot0.plot(theta);
title('六轴机械臂模型');

%% 加入teach指令，则可调整各个关节角度
robot1 = SerialLink(L,'name','sixsix');
f = 2;
figure(f)
view(3);
robot1.plot(theta);
robot1.teach
title('六轴机械臂模型可调节');

%% 2.2求解运动学正解
robot2 = SerialLink(L,'name','sixsixsix');
theta2 = [pi 0 -pi/3 pi/4 0 0];%%[0.1,0,0,0,0,0];               %实验二指定的关节角
p=robot2.fkine(theta2)                   %fkine正解函数，根据关节角theta，求解出末端位姿p
q=ikine(robot2,p)                        %ikine逆解函数，根据末端位姿p，求解出关节角q

%% 2.3 jtraj 已知初始和终止的关节角度，利用五次多项式来规划轨迹
theta1 = [pi/3 pi/2 -pi/3 pi/4 pi/5 pi/6];%%[0.1,0,0,0,0,0];               %实验二指定的关节角
theta2 = [pi/2 pi/5 -pi/4 pi/2 pi/3 pi/4];%%[0.1,0,0,0,0,0];               %实验二指定的关节角

%%T1=transl(0.6,0.5,0.2);                        %根据给定起始点，得到起始点位姿
%%T2=transl(0,0.6,0.4);                        %根据给定终止点，得到终止点位姿

T1=robot2.fkine(theta1);
T2=robot2.fkine(theta2);
init_ang=robot2.ikine(T1);                %根据起始点位姿，得到起始点关节角
targ_ang=robot2.ikine(T2);                %根据终止点位姿，得到终止点关节角
step = 50;
f = 3;

%轨迹规划方法
figure(f)
[q ,qd, qdd]=jtraj(init_ang,targ_ang,step); %五次多项式轨迹，得到关节角度，角速度，角加速度，50为采样点个数
grid on
T=robot2.fkine(q);                        %根据插值，得到末端执行器位姿
nT=T.T;
plot3(squeeze(nT(1,4,:)),squeeze(nT(2,4,:)),squeeze(nT(3,4,:)));%输出末端轨迹
title('输出末端轨迹');
robot2.plot(q);                            %动画演示 

%% 求解位置、速度、加速度变化曲线
f = 4;
figure(f)
subplot(3,2,[1,3]);                     %subplot 对画面分区 三行两列 占用1到3的位置
plot3(squeeze(nT(1,4,:)),squeeze(nT(2,4,:)),squeeze(nT(3,4,:)));%输出末端轨迹
robot2.plot(q);                            %动画演示

figure(f)
subplot(3, 2, 2);
i = 1:6;
plot(q(:,1));
title('位置');
grid on;

figure(f)
subplot(3, 2, 4);
i = 1:6;
plot(qd(:,1));
title('速度');
grid on;

figure(f)
subplot(3, 2, 6);
i = 1:6;
plot(qdd(:,1));
title('加速度');
grid on;

t = robot2.fkine(q);                    %运动学正解
rpy=tr2rpy(t);                           %t中提取姿态
pos=transl(t);
figure(f)
subplot(3,2,5);
plot2(rpy);
%%plot2(pos);
%% ctraj规划轨迹 考虑末端执行器在两个笛卡尔位姿之间移动  
f = 5;
T0 = robot2.fkine(init_ang);            %运动学正解
T1 = robot2.fkine(targ_ang);            %运动学正解

Tc = ctraj(T0,T1,step);                  %得到每一步的T阵

tt = transl(Tc);
figure(f)
plot2(tt,'r');
title('直线轨迹');